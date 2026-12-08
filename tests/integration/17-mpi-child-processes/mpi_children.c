// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <errno.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

static void child_work(unsigned int duration)
{
    while (duration != 0)
        duration = sleep(duration);
}

static int wait_for_children(const pid_t children[], int count)
{
    int failed = 0;

    // Reap every child, even if an earlier child failed.
    for (int i = 0; i < count; i++)
    {
        int status;
        pid_t result;
        do
        {
            result = waitpid(children[i], &status, 0);
        } while (result == -1 && errno == EINTR);

        if (result == -1 || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
            failed = 1;
    }

    return failed;
}

static int fork_grandchild(unsigned int duration)
{
    pid_t grandchild = fork();

    if (grandchild == 0)
    {
        child_work(duration);
        _exit(0);
    }

    if (grandchild == -1)
    {
        perror("fork grandchild");
        return 1;
    }

    return wait_for_children(&grandchild, 1);
}

int main(int argc, char **argv)
{
    unsigned int duration = argc > 1 ? atoi(argv[1]) : 20;
    int child_count = argc > 2 ? atoi(argv[2]) : 2;
    int nested = argc > 3;

    int rank;
    pid_t children[child_count];

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    for (int i = 0; i < child_count; i++)
    {
        children[i] = fork();

        // Forked helpers exit here and leave MPI calls to the launcher rank.
        if (children[i] == 0)
        {
            if (nested)
                _exit(fork_grandchild(duration));

            child_work(duration);
            _exit(0);
        }

        if (children[i] == -1)
        {
            perror("fork");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    printf("MPI_CHILDREN_READY rank=%d\n", rank);
    fflush(stdout);

    int failed = wait_for_children(children, child_count);
    if (!failed)
    {
        printf("MPI_CHILDREN_DONE rank=%d\n", rank);
        fflush(stdout);
    }

    MPI_Finalize();
    return failed;
}
