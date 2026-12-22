/*
 * Copyright (c) 2020, NVIDIA CORPORATION. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

#include <string>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>
#include <iostream>
#include <vector>
#include <assert.h>
#include <locale>
#include <codecvt>
#include <mutex>
#include <dlfcn.h>
#include "nvdsinfer.h"
#include <fstream>

using namespace std;
using std::string;
using std::vector;

static std::mutex dict_mutex;
static bool dict_ready=false;
std::vector<string> dict_table;

extern "C" bool NvDsInferParseCustomNVPlate(
                     std::vector<NvDsInferLayerInfo> const &outputLayersInfo,
                     NvDsInferNetworkInfo const &networkInfo, float classifierThreshold,
                     std::vector<NvDsInferAttribute> &attrList, std::string &attrString);

/* Directory holding this shared library, used to look for dict.txt so the
 * parser does not depend on the directory the app was started from. */
static string lprGetLibDir()
{
    Dl_info info;
    if (dladdr((void *) &NvDsInferParseCustomNVPlate, &info) != 0 &&
            info.dli_fname != NULL) {
        string path(info.dli_fname);
        size_t pos = path.find_last_of('/');
        if (pos != string::npos)
            return path.substr(0, pos + 1);
    }
    return "";
}

static bool lprReadDict(const string &path)
{
    ifstream fdict(path.c_str());
    if (!fdict.is_open())
        return false;

    vector<string> entries;
    string line;
    while (getline(fdict, line)) {
        entries.push_back(line);
    }
    fdict.close();

    if (entries.empty())
        return false;

    dict_table.swap(entries);
    return true;
}

/* dict.txt is searched for in this order: $NVDS_LPR_DICT, the working
 * directory, the directory of this library, the sample app directories. */
static bool lprLoadDict()
{
    if (dict_ready && !dict_table.empty())
        return true;

    vector<string> candidates;
    const char *env_dict = getenv("NVDS_LPR_DICT");
    if (env_dict && env_dict[0])
        candidates.push_back(env_dict);

    candidates.push_back("dict.txt");

    string lib_dir = lprGetLibDir();
    if (!lib_dir.empty()) {
        candidates.push_back(lib_dir + "dict.txt");
        candidates.push_back(lib_dir + "../deepstream-lpr-app/dict.txt");
        candidates.push_back(lib_dir + "../dict.txt");
    }

    for (size_t i = 0; i < candidates.size(); i++) {
        if (lprReadDict(candidates[i])) {
            dict_ready = true;
            return true;
        }
    }

    cerr << "LPR parser: failed to open the LPR dictionary. Tried:";
    for (size_t i = 0; i < candidates.size(); i++)
        cerr << " " << candidates[i];
    cerr << endl << "LPR parser: copy dict_us.txt (or dict_ch.txt) to dict.txt in the "
         << "working directory, or set NVDS_LPR_DICT to its absolute path." << endl;
    return false;
}

static bool lprValidOutput(const NvDsInferLayerInfo *layer,
                          NvDsInferDataType type, unsigned int count)
{
    return layer && !layer->isInput && layer->buffer &&
        layer->dataType == type && layer->inferDims.numElements >= count;
}

extern "C"
{

bool NvDsInferParseCustomNVPlate(std::vector<NvDsInferLayerInfo> const &outputLayersInfo,
                                 NvDsInferNetworkInfo const &networkInfo, float classifierThreshold,
                                 std::vector<NvDsInferAttribute> &attrList, std::string &attrString)
{
    attrString.clear();

    {
        std::lock_guard<std::mutex> lock(dict_mutex);
        if (!lprLoadDict())
            return false;
    }

    /* Pick the ArgMax (character index) and Max (confidence) outputs.
     * TensorRT 10 reports the ArgMax tensor as INT32 in most configs but the
     * upstream LPRNet .etlt can also be built with a FLOAT ArgMax, so match
     * by layer name first and fall back to the element type. */
    const NvDsInferLayerInfo *indices = NULL;
    const NvDsInferLayerInfo *confidence = NULL;
    for (size_t li = 0; li < outputLayersInfo.size(); li++) {
        const NvDsInferLayerInfo &layer = outputLayersInfo[li];
        if (layer.isInput || !layer.buffer)
            continue;
        const bool is_argmax = layer.layerName &&
            strcasestr(layer.layerName, "argmax") != NULL;
        if (is_argmax) {
            if (!indices &&
                (layer.dataType == FLOAT || layer.dataType == INT32))
                indices = &layer;
        } else if (layer.dataType == FLOAT && !confidence) {
            confidence = &layer;
        }
    }
    if (!indices) {
        cerr << "LPR parser: no ArgMax output tensor found, outputs:";
        for (size_t li = 0; li < outputLayersInfo.size(); li++) {
            cerr << " " << (outputLayersInfo[li].layerName ?
                    outputLayersInfo[li].layerName : "<unnamed>")
                 << "(datatype=" << outputLayersInfo[li].dataType << ")";
        }
        cerr << endl << "LPR parser: check output-blob-names in the LPR config file." << endl;
        return false;
    }

    /* Number of time steps: the ArgMax tensor length when known, otherwise the
     * network width divided by the LPRNet down-sampling factor. */
    unsigned int seq_len = networkInfo.width / 4;
    if (indices->inferDims.numElements > 0 && indices->inferDims.numElements <= 256)
        seq_len = indices->inferDims.numElements;
    if (seq_len == 0 || seq_len > 256)
        return false;

    const size_t blank_idx = dict_table.size();
    vector<int> str_idxes;
    int prev = -1;
    double bank_softmax_max[256] = {0.0};
    unsigned int valid_bank_count = 0;

    for (unsigned int seq_id = 0; seq_id < seq_len; seq_id++) {
        int curr_data;
        if (indices->dataType == INT32)
            curr_data = static_cast<const int *>(indices->buffer)[seq_id];
        else
            curr_data = static_cast<int>(
                static_cast<const float *>(indices->buffer)[seq_id] + 0.5f);

        if (curr_data < 0 || static_cast<size_t>(curr_data) > blank_idx)
            continue;

        bool do_softmax = false;
        if (seq_id == 0 || curr_data != prev) {
            str_idxes.push_back(curr_data);
            if (static_cast<size_t>(curr_data) != blank_idx)
                do_softmax = true;
        }
        prev = curr_data;

        if (do_softmax && valid_bank_count < 256) {
            bank_softmax_max[valid_bank_count] = confidence ?
                static_cast<const float *>(confidence->buffer)[seq_id] : 1.0;
            valid_bank_count++;
        }
    }

    for (size_t id = 0; id < str_idxes.size(); id++) {
        if (static_cast<size_t>(str_idxes[id]) != blank_idx)
            attrString += dict_table[str_idxes[id]];
    }

    /* Ignore short strings, they are likely wrong plate reads. */
    if (valid_bank_count >= 3) {
        NvDsInferAttribute LPR_attr = {};
        LPR_attr.attributeIndex = 0;
        LPR_attr.attributeValue = 1;
        LPR_attr.attributeLabel = strdup(attrString.c_str());
        for (unsigned int count = 0; count < valid_bank_count; count++)
            LPR_attr.attributeConfidence *= bank_softmax_max[count];
        attrList.push_back(LPR_attr);
    }

    return true;
}

}//end of extern "C"
