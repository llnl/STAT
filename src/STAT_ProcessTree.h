// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef STAT_PROCESS_TREE_H
#define STAT_PROCESS_TREE_H

#include <set>
#include <string>

// Linux process inspection for daemon sampling and process control.
namespace StatProcessTree
{
    //! Return the direct children of all threads in a process.
    std::set<int> getDirectChildren(int pid);

    //! Read the kernel process name.
    std::string getProcComm(int pid);

    //! Return application descendants, excluding exited processes and filesystem-helper subtrees.
    std::set<int> getProcessTreeDescendants(int pid);

    //! Read whether Linux reports a stopped target; return false with errno on failure.
    bool isProcessStopped(int pid, bool &stopped);

    //! Identify container filesystem helpers that must remain running during sampling.
    bool isContainerFilesystemHelper(int pid);
}

#endif
