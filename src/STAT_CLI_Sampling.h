// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

// STATbin and the Remote Connect server both call sampleCliTraces() to collect CLI stack samples.

#ifndef STAT_CLI_SAMPLING_H
#define STAT_CLI_SAMPLING_H

#include "STAT_FrontEnd.h"
#include <vector>
#include <string>
#include <chrono>
#include <thread>

// Sample an attached frontend and append DOT paths to graphs in collection order. The caller detaches.
// An interactive GUI uses separate pause/sample/resume requests instead.
inline StatError_t sampleCliTraces(STAT_FrontEnd *frontend, unsigned int flags,
        unsigned int count, unsigned int interval, unsigned int retries, unsigned int retryDelay,
        unsigned int threadLimit, const char *pythonMode, bool comprehensive, bool individual,
        std::vector<std::string> &graphs)
{
    const unsigned int details[] = {0, STAT_SAMPLE_MODULE_OFFSET, STAT_SAMPLE_PC, STAT_SAMPLE_LINE, 0};
    const unsigned int detailMask = STAT_SAMPLE_MODULE_OFFSET | STAT_SAMPLE_PC | STAT_SAMPLE_LINE;

    // Comprehensive sampling takes four detail views before the final function-only series.
    for (unsigned int pass = 0; pass < (comprehensive ? 5u : 1u); ++pass)
    {
        unsigned int type = comprehensive ? ((flags & ~detailMask) | details[pass]) : flags;
        const unsigned int traces = comprehensive && pass < 4 ? 1 : count;
        type |= STAT_SAMPLE_CLEAR_ON_SAMPLE;
        StatError_t result = STAT_OK;

        for (unsigned int i = 0; i < traces; ++i)
        {
            result = frontend->pause();
            if (result == STAT_APPLICATION_EXITED)
                break;
            if (result != STAT_OK)
                return result;

            result = frontend->sampleStackTraces(type, 1, interval, retries, retryDelay, threadLimit,
                                                 true, "NULL", pythonMode);
            if (result == STAT_APPLICATION_EXITED)
                break;
            if (result != STAT_OK)
                return result;

            if (individual)
            {
                result = frontend->gatherLastTrace();
                if (result != STAT_OK)
                    return result;
                graphs.push_back(frontend->getLastDotFilename());
            }

            // The first four comprehensive views describe the same paused application.
            if (!comprehensive || pass == 3)
            {
                result = frontend->resume();
                if (result == STAT_APPLICATION_EXITED)
                    break;
                if (result != STAT_OK)
                    return result;
                if (i + 1 < traces)
                    std::this_thread::sleep_for(std::chrono::milliseconds(interval));
            }
            type &= ~STAT_SAMPLE_CLEAR_ON_SAMPLE;
        }

        StatError_t gathered = traces > 1 ? frontend->gatherTraces() : frontend->gatherLastTrace();
        if (gathered != STAT_OK)
            return gathered;
        graphs.push_back(frontend->getLastDotFilename());
        if (result == STAT_APPLICATION_EXITED)
            break;
    }
    return STAT_OK;
}
#endif
