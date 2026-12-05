/*
Copyright (c) 2007-2020, Lawrence Livermore National Security, LLC.
Produced at the Lawrence Livermore National Laboratory
Written by Gregory Lee [lee218@llnl.gov], Dorian Arnold, Matthew LeGendre, Dong Ahn, Bronis de Supinski, Barton Miller, Martin Schulz, Niklas Nielson, Nicklas Bo Jensen, Jesper Nielson, and Sven Karlsson.
LLNL-CODE-750488.
All rights reserved.

This file is part of STAT. For details, see http://www.github.com/LLNL/STAT. Please also read STAT/LICENSE.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

        Redistributions of source code must retain the above copyright notice, this list of conditions and the disclaimer below.
        Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the disclaimer (as noted below) in the documentation and/or other materials provided with the distribution.
        Neither the name of the LLNS/LLNL nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL LAWRENCE LIVERMORE NATIONAL SECURITY, LLC, THE U.S. DEPARTMENT OF ENERGY OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/


#include "config.h"

#include "STAT_FrontEnd.h"
#include "STAT_CLI_Sampling.h"

#ifdef DYSECTAPI
  #include "DysectAPI/DysectAPIFE.h"
#endif

using namespace std;
using namespace MRN;

#ifdef DYSECTAPI
using namespace DysectAPI;
#endif


// Select PyStack frame detail; -w independently controls which threads are sampled.
typedef enum
{
    STAT_PYSTACK_PYTHON_ONLY = 0,    // Default: collect Python frames only.
    STAT_PYSTACK_PYTHON_AND_NATIVE  // --native: include C/C++ frames alongside Python frames.
} StatPyStackNativeMode_t;

//! A struct to encapsulate user command line args
typedef struct
{
    int sleepTime;                          /*!< the sleep duration */
    unsigned int pid;                       /*!< the job launcher PID */
    unsigned int nTraces;                   /*!< the number of traces to gather*/
    unsigned int traceFrequency;            /*!< the time between samples */
    unsigned int nRetries;                  /*!< the number of retries per sample */
    unsigned int retryFrequency;            /*!< the time between retries */
    unsigned int nDaemonsPerNode;           /*!< the number of retries per sample */
    unsigned int maxDaemonNumThreads;       /*!< the max # threads per daemon */
    char topologySpecification[BUFSIZE];    /*!< the topology specification */
    char *remoteNode;                       /*!< the remote node running the job launcher */
    char *nodeList;                         /*!< the CP node list */
    bool individualSamples;                 /*!< whether to gather individual samples when sampling multiple */
    bool comprehensive;                     /*!< whether to gather a comprehensive set of samples */
    StatPyStackNativeMode_t pystackNativeMode; /*!< per-sample native-frame selection for PyStack */
    StatCpPolicy_t cpPolicy;                /*!< whether to use the application nodes to run communication processes */
    StatLaunch_t applicationOption;         /*!< attach or launch case */
    StatDaemonBackend_t daemonBackend;      /*!< stack backend to initialize in STATD */
    unsigned int sampleType;                /*!< the sample level of detail */
    StatTopology_t topologyType;            /*!< the topology specification type */
#ifdef DYSECTAPI
    int dysectArgc;
    char **dysectArgv;
#endif
} StatArgs_t;

//! Apply the settings and target already parsed by the shared stat-cl command line.
StatError_t applyCliSettings(StatArgs_t *statArgs, STAT_FrontEnd *statFrontEnd, int argc, char **argv);

//! Sleeps for requested amount of time and prints a message to inform the user
void mySleep(int sleepTime);


//! Builds the comma-separated backend list shown in help and invalid-option errors.
//! Includes only collectors enabled in this build.
static string statStackBackendChoices()
{
    string choices = "dyninst";
#ifdef STAT_ENABLE_PYSTACK_BACKEND
    choices += ", pystack";
#endif
#ifdef STAT_GDB_BE
    choices += ", gdb";
#endif
    return choices;
}

//! Chooses which backend the STAT daemons use to collect stack traces
/*!
    Keeps the CLI sampling flags and daemon backend selection consistent.
    For example, --pystack -C srun ... still launches the application through LaunchMON,
    but uses PyStack to collect its stacks. The -C launch or existing-process attach choice is preserved.
    \param[in,out] statArgs - the options to update
    \param statFrontEnd - the STAT Frontend object used to report argument errors
    \param backendName - "dyninst" or "pystack"; PyStack must be enabled in this build
    \return STAT_OK on success, STAT_ARG_ERROR for an unknown or unavailable backend
*/
StatError_t setStackBackend(StatArgs_t *statArgs, STAT_FrontEnd *statFrontEnd, const char *backendName)
{
    if (backendName == NULL)
    {
        statFrontEnd->printMsg(STAT_ARG_ERROR, __FILE__, __LINE__, "Stack backend must be one of: %s\n", statStackBackendChoices().c_str());
        return STAT_ARG_ERROR;
    }

    statArgs->sampleType &= ~(STAT_SAMPLE_PYSTACK);

    if (strcmp(backendName, "dyninst") == 0)
    {
        statArgs->daemonBackend = STAT_DAEMON_BACKEND_NATIVE;
        return STAT_OK;
    }


#ifdef STAT_GDB_BE
    if (strcmp(backendName, "gdb") == 0)
    {
        statArgs->daemonBackend = STAT_DAEMON_BACKEND_GDB;
        statArgs->applicationOption = STAT_GDB_ATTACH;
        return STAT_OK;
    }
#endif
    if (strcmp(backendName, "pystack") == 0)
    {
#ifdef STAT_ENABLE_PYSTACK_BACKEND
        statArgs->sampleType |= STAT_SAMPLE_PYSTACK;
        statArgs->daemonBackend = STAT_DAEMON_BACKEND_PYSTACK;
        return STAT_OK;
#else
        statFrontEnd->printMsg(STAT_ARG_ERROR, __FILE__, __LINE__, "PyStack support was not enabled in this build\n");
        return STAT_ARG_ERROR;
#endif
    }

    statFrontEnd->printMsg(STAT_ARG_ERROR, __FILE__, __LINE__, "Unknown stack backend '%s'; expected one of: %s\n", backendName, statStackBackendChoices().c_str());
    return STAT_ARG_ERROR;
}


#ifdef DYSECTAPI
bool dysectApiEnabled = false;
char *dysectApiSessionPath = NULL;
int dysectTimeout = 0;
#endif


//! main() function to run STAT
/*!
    \param argc - the number of arguments
    \param argv - the arguments
    \return 0 on success
*/
int main(int argc, char **argv)
{
    struct timeval timeStamp;
    struct tm *localtimeResult;
    time_t currentTime;
    char timeBuf[BUFSIZE];
    STAT_FrontEnd *statFrontEnd;
    StatError_t statError, retval = STAT_OK;
    string invocationString;
    StatArgs_t *statArgs;

    // Report build capabilities to the local CLI parser before creating a frontend.
    if (argc == 2 && strcmp(argv[1], "--cli-features") == 0)
    {
        string features = statStackBackendChoices();
#ifdef OMP_STACKWALKER
        features += ", openmp";
#endif
#ifdef DYSECTAPI
        features += ", dysect";
#endif
        puts(features.c_str());
        return 0;
    }

    // Direct STATbin invocations use the same CLI grammar as the installed stat-cl wrapper.
    if (argc < 2 || strcmp(argv[1], "--resolved-settings") != 0)
    {
        vector<const char *> command = {STAT_JOB_PYTHON, STAT_CL_SCRIPT, "cl-native", argv[0]};
        command.insert(command.end(), argv + 1, argv + argc);
        command.push_back(NULL);
        execvp(command[0], const_cast<char *const *>(command.data()));
        perror("Cannot start STAT CLI");
        return 1;
    }

    statFrontEnd = STAT_FrontEnd::make();

    /* Parse arguments and fill in class variables */
    statArgs = (StatArgs_t *)calloc(1, sizeof(StatArgs_t));
    if (statArgs == NULL)
    {
        statFrontEnd->printMsg(STAT_ALLOCATE_ERROR, __FILE__, __LINE__, "Failed to calloc statArgs\n");
        delete statFrontEnd;
        return -1;
    }

    statError = applyCliSettings(statArgs, statFrontEnd, argc, argv);
    if (statError != STAT_OK)
    {
        if (statError != STAT_WARNING)
            statFrontEnd->printMsg(statError, __FILE__, __LINE__, "Failed to parse arguments\n");
        delete statFrontEnd;
        free(statArgs);
        if (statError != STAT_WARNING)
            return -1;
        else
            return 0;
    }

    gettimeofday(&timeStamp, NULL);
    currentTime = timeStamp.tv_sec;
    localtimeResult = localtime(&currentTime);
    if (localtimeResult == NULL)
        statFrontEnd->printMsg(STAT_WARNING, __FILE__, __LINE__, "localtime() returned NULL %s\n", strerror(errno));
    else if (strftime(timeBuf, BUFSIZE, "%Y-%m-%d-%T", localtimeResult) != 0)
        statFrontEnd->printMsg(STAT_STDOUT, __FILE__, __LINE__, "STAT started at %s\n", timeBuf);
    else
        statFrontEnd->printMsg(STAT_WARNING, __FILE__, __LINE__, "strftime() returned 0\n");

    // Keep the user-facing command in the performance log.
    invocationString = string("STAT invoked with: ") + argv[2];
    statFrontEnd->addPerfData(invocationString.c_str(), -1.0);

    /* If we're just attaching, sleep here */
    if (statArgs->applicationOption == STAT_ATTACH || statArgs->applicationOption == STAT_SERIAL_ATTACH || statArgs->applicationOption == STAT_SERIAL_GDB_ATTACH || statArgs->applicationOption == STAT_GDB_ATTACH || statArgs->applicationOption == STAT_PYSTACK_ATTACH || statArgs->applicationOption == STAT_SERIAL_PYSTACK_ATTACH)
        mySleep(statArgs->sleepTime);

    /* Launch the Daemons */
    statFrontEnd->setNDaemonsPerNode(statArgs->nDaemonsPerNode);
    statFrontEnd->setApplicationOption(statArgs->applicationOption);
    statFrontEnd->setDaemonBackend(statArgs->daemonBackend);
    if (statArgs->applicationOption == STAT_ATTACH || statArgs->applicationOption == STAT_GDB_ATTACH || statArgs->applicationOption == STAT_PYSTACK_ATTACH)
        statError = statFrontEnd->attachAndSpawnDaemons(statArgs->pid, statArgs->remoteNode);
    else if (statArgs->applicationOption == STAT_LAUNCH)
        statError = statFrontEnd->launchAndSpawnDaemons(statArgs->remoteNode);
    else
        statError = statFrontEnd->setupForSerialAttach();
    if (statError != STAT_OK)
    {
        statFrontEnd->printMsg(statError, __FILE__, __LINE__, "Failed to launch MRNet tree()\n");
        statFrontEnd->shutDown();
        delete statFrontEnd;
        free(statArgs);
        return -1;
    }

    /* Launch the MRNet Tree */
    statError = statFrontEnd->launchMrnetTree(statArgs->topologyType, statArgs->topologySpecification, statArgs->nodeList, true, statArgs->cpPolicy);
    if (statError != STAT_OK)
    {
        statFrontEnd->printMsg(statError, __FILE__, __LINE__, "Failed to launch MRNet tree()\n");
        statFrontEnd->shutDown();
        delete statFrontEnd;
        free(statArgs);
        return -1;
    }

    statError = statFrontEnd->setupConnectedMrnetTree();
    if (statError != STAT_OK)
    {
        statFrontEnd->printMsg(statError, __FILE__, __LINE__, "Failed to setup connected MRNet tree\n");
        delete statFrontEnd;
        free(statArgs);
        return -1;
    }

    /* Attach to the application */
    statError = statFrontEnd->attachApplication();
    if (statError != STAT_OK)
    {
        statFrontEnd->printMsg(statError, __FILE__, __LINE__, "Failed to attach to application\n");
        statFrontEnd->shutDown();
        delete statFrontEnd;
        free(statArgs);
        return -1;
    }

    /* If we're launching, sleep here to let the job start */
#ifdef DYSECTAPI
    if (statArgs->applicationOption == STAT_LAUNCH && dysectApiEnabled == false)
#else
    if (statArgs->applicationOption == STAT_LAUNCH)
#endif
    {
        statError = statFrontEnd->resume();
        if (statError != STAT_OK)
        {
            statFrontEnd->printMsg(statError, __FILE__, __LINE__, "Failed to resume application\n");
            statFrontEnd->shutDown();
            delete statFrontEnd;
            free(statArgs);
            return -1;
        }
        mySleep(statArgs->sleepTime);
    }

#ifdef SBRS
    sleep(1);
#endif

#ifdef DYSECTAPI
    if (dysectApiEnabled)
    {
        statFrontEnd->printMsg(STAT_STDOUT, __FILE__, __LINE__, "\n## Prototype DysectAPI enabled ##\n");
        statFrontEnd->printMsg(STAT_STDOUT, __FILE__, __LINE__, "Notice: Traditional sampling is disabled troughout session!\n");

        statError = statFrontEnd->dysectSetup(dysectApiSessionPath, dysectTimeout, statArgs->dysectArgc, statArgs->dysectArgv);
        if (statError != STAT_OK)
        {
            statFrontEnd->printMsg(statError, __FILE__, __LINE__, "Failed to setup Dysect session\n");
            statFrontEnd->shutDown();
            delete statFrontEnd;
            free(statArgs);
            return -1;
        }

        statError = statFrontEnd->resume();
        if (statError != STAT_OK)
        {
            statFrontEnd->printMsg(statError, __FILE__, __LINE__, "Failed to resume application\n");
            statFrontEnd->shutDown();
            delete statFrontEnd;
            free(statArgs);
            return -1;
        }
        mySleep(statArgs->sleepTime);

        statError = statFrontEnd->dysectListen(true);
        if (statError != STAT_OK)
        {
            statFrontEnd->printMsg(statError, __FILE__, __LINE__, "Dysect session failed\n");
            statFrontEnd->shutDown();
            delete statFrontEnd;
            free(statArgs);
            return -1;
        }
    } /* if dysectApiEnabled */
    else
    {
#endif

    vector<string> graphs;
    retval = sampleCliTraces(statFrontEnd, statArgs->sampleType, statArgs->nTraces ? statArgs->nTraces : 1,
                             statArgs->traceFrequency, statArgs->nRetries, statArgs->retryFrequency,
                             statArgs->maxDaemonNumThreads,
                             statArgs->pystackNativeMode == STAT_PYSTACK_PYTHON_AND_NATIVE ? "Python + Native" : "Python Only",
                             statArgs->comprehensive, statArgs->individualSamples, graphs);
    if (retval != STAT_OK)
        statFrontEnd->printMsg(retval, __FILE__, __LINE__, "Failed to collect CLI samples\n");
#ifdef DYSECTAPI
    } /* else dysectApiEnabled */
#endif

    /* Detach from the application */
    statError = statFrontEnd->detachApplication();
    if (statError != STAT_OK)
        statFrontEnd->printMsg(statError, __FILE__, __LINE__, "Failed to detach from application\n");

    statFrontEnd->shutDown();
    statFrontEnd->printMsg(STAT_STDOUT, __FILE__, __LINE__, "\nResults written to %s\n\n", statFrontEnd->getOutDir());

    delete statFrontEnd;
    free(statArgs);
    return retval == STAT_OK && statError == STAT_OK ? 0 : -1;
}

//! Apply the Python CLI's resolved configuration to the native frontend.
StatError_t applyCliSettings(StatArgs_t *statArgs, STAT_FrontEnd *statFrontEnd, int argc, char **argv)
{
    int i = 3;
    if (argc <= i)
        return STAT_ARG_ERROR;
    unsigned int logType = 0;
    char logOutDir[BUFSIZE];
    bool createJob = false, serialJob = false;
    string remotePid, remoteHost;
    string::size_type colonPos;
    StatError_t statError;
    enum { STAT_OPT_WITH_CHILDREN = 1000, STAT_OPT_BACKEND, STAT_OPT_NATIVE };
    snprintf(logOutDir, BUFSIZE, "NULL");
    statArgs->sleepTime = -1;
    statArgs->topologyType = STAT_TOPOLOGY_AUTO;
    snprintf(statArgs->topologySpecification, BUFSIZE, "0");

    // Every setting is a key/value pair. After the separator all arguments belong to the target.
    while (i < argc && strcmp(argv[i], "--") != 0)
    {
        const string key(argv[i++]);
        if (i == argc)
            return STAT_ARG_ERROR;
        char *value = argv[i++];
        int opt;
        if (key == "backend") opt = STAT_OPT_BACKEND;
        else if (key == "children") opt = STAT_OPT_WITH_CHILDREN;
        else if (key == "native") opt = STAT_OPT_NATIVE;
        else if (key.size() == 1) opt = key[0];
        else return STAT_ARG_ERROR;

        switch (opt)
        {
        case 'v':
            statFrontEnd->setVerbose(STAT_VERBOSE_FULL);
            break;
        case 'q':
            statFrontEnd->setVerbose(STAT_VERBOSE_ERROR);
            break;
        case 'w':
            statArgs->sampleType |= STAT_SAMPLE_THREADS;
            break;
        case 'y':
            statArgs->sampleType |= STAT_SAMPLE_PYTHON;
            break;
        case STAT_OPT_BACKEND:
            // Select the daemon sampler independently of launch or attach mode.
            statError = setStackBackend(statArgs, statFrontEnd, value);
            if (statError != STAT_OK)
                return statError;
            break;
        case STAT_OPT_NATIVE:
            // Request C/C++ frame detail; -w still controls which threads are included.
            statArgs->pystackNativeMode = STAT_PYSTACK_PYTHON_AND_NATIVE;
            break;
        case STAT_OPT_WITH_CHILDREN:
            // Include child processes independently of backend and thread selection.
            statArgs->sampleType |= STAT_SAMPLE_CHILDREN;
            break;
        case 'P':
            statArgs->sampleType |= STAT_SAMPLE_PC;
            break;
        case 'm':
            statArgs->sampleType |= STAT_SAMPLE_MODULE_OFFSET;
            break;
        case 'i':
            statArgs->sampleType |= STAT_SAMPLE_LINE;
            break;
        case 'o':
#ifdef OMP_STACKWALKER
            statArgs->sampleType |= STAT_SAMPLE_OPENMP;
#endif
            break;
        case 'c':
            statArgs->comprehensive = true;
            break;
        case 'd':
            statArgs->topologyType = STAT_TOPOLOGY_DEPTH;
            snprintf(statArgs->topologySpecification, BUFSIZE, "%s", value);
            break;
        case 'f':
            statArgs->topologyType = STAT_TOPOLOGY_FANOUT;
            snprintf(statArgs->topologySpecification, BUFSIZE, "%s", value);
            break;
        case 'u':
            statArgs->topologyType = STAT_TOPOLOGY_USER;
            snprintf(statArgs->topologySpecification, BUFSIZE, "%s", value);
            break;
        case 'S':
            statArgs->individualSamples = true;
            break;
        case 'A':
            statArgs->cpPolicy = STAT_CP_SHAREAPPNODES;
            break;
        case 'x':
            statArgs->cpPolicy = STAT_CP_EXCLUSIVE;
            break;
        case 'n':
            statArgs->nodeList = strdup(value);
            if (statArgs->nodeList == NULL)
            {
                statFrontEnd->printMsg(STAT_ALLOCATE_ERROR, __FILE__, __LINE__, "%s Failed to strdup(%s) to statArgs->nodeList\n", strerror(errno), value);
                return STAT_ALLOCATE_ERROR;
            }
            break;
        case 'N':
            statFrontEnd->setNodeListFile(strdup(value));
            break;
        case 'p':
            statFrontEnd->setProcsPerNode(atoi(value));
            break;
        case 'j':
            statError = statFrontEnd->setJobId(value);
            if (statError != STAT_OK)
            {
                statFrontEnd->printMsg(statError, __FILE__, __LINE__, "Failed to set job ID\n");
                return statError;
            }
            break;
        case 'r':
            statArgs->nRetries = strtoul(value, NULL, 10);
            break;
        case 'R':
            statArgs->retryFrequency = strtoul(value, NULL, 10);
            break;
        case 't':
            statArgs->nTraces = atoi(value);
            break;
        case 'T':
            statArgs->traceFrequency = strtoul(value, NULL, 10);
            break;
        case 'D':
            statError = statFrontEnd->setToolDaemonExe(value);
            if (statError != STAT_OK)
            {
                statFrontEnd->printMsg(statError, __FILE__, __LINE__, "Failed to set tool daemon exe path\n");
                return statError;
            }
            break;
        case 'F':
            statError = statFrontEnd->setFilterPath(value);
            if (statError != STAT_OK)
            {
                statFrontEnd->printMsg(statError, __FILE__, __LINE__, "Failed to set filter path\n");
                return statError;
            }
            break;
        case 's':
            statArgs->sleepTime = atoi(value);
            if (statArgs->sleepTime <= 0)
            {
                statFrontEnd->printMsg(STAT_ARG_ERROR, __FILE__, __LINE__, "'%s' is not a valid timeout, must be a positive integer\n", value);
                return STAT_ARG_ERROR;
            }
            break;
        case 'l':
            if (strcmp(value, "FE") == 0)
                logType |= STAT_LOG_FE;
            else if (strcmp(value, "BE") == 0)
                logType |= STAT_LOG_BE;
            else if (strcmp(value, "CP") == 0)
                logType |= STAT_LOG_CP;
            else if (strcmp(value, "SW") == 0)
                logType |= STAT_LOG_SW;
            else if (strcmp(value, "SWERR") == 0)
                logType |= STAT_LOG_SWERR;
            else
            {
                statFrontEnd->printMsg(STAT_ARG_ERROR, __FILE__, __LINE__, "Log option must equal FE, BE, CP, SW, SWERR, you entered %s\n", value);
                return STAT_ARG_ERROR;
            }
            break;
        case 'L':
            snprintf(logOutDir, BUFSIZE, "%s", value);
            break;
        case 'M':
            logType |= STAT_LOG_MRN;
            break;
        case 'U':
            statArgs->sampleType |= STAT_SAMPLE_COUNT_REP;
            break;
#ifdef STAT_GDB_BE
        case 'W':
            statArgs->sampleType |= STAT_SAMPLE_DEVICE_THREADS;
            break;
        case 'Q':
            statArgs->sampleType |= STAT_SAMPLE_CUDA_QUICK;
            break;
#endif
        case 'z':
            statArgs->nDaemonsPerNode = atoi(value);
            break;
        case 'H':
            statArgs->maxDaemonNumThreads = atoi(value);
            break;
#ifdef DYSECTAPI
        case 'X':
            setenv("STAT_GROUP_OPS", "1", 1);
            dysectApiEnabled = true;
            dysectApiSessionPath = strdup(value);
            break;
        case 'b':
            dysectTimeout = atoi(value);
            if (dysectTimeout <= 0)
            {
                statFrontEnd->printMsg(STAT_ARG_ERROR, __FILE__, __LINE__, "'%s' is not a valid timeout, must be a positive integer\n", value);
                return STAT_ARG_ERROR;
            }
            break;
        case 'Y':
            statArgs->dysectArgc++;
            statArgs->dysectArgv = (char **)realloc(statArgs->dysectArgv, statArgs->dysectArgc * sizeof(char *));
            if (statArgs->dysectArgv == NULL)
            {
                statFrontEnd->printMsg(STAT_ALLOCATE_ERROR, __FILE__, __LINE__, "Failed to realloc dysectArgv %d for %s\n", statArgs->dysectArgc, value);
                return STAT_ALLOCATE_ERROR;
            }
            statArgs->dysectArgv[statArgs->dysectArgc - 1] = strdup(value);
            break;
#endif
        default:
            return STAT_ARG_ERROR;
        }
    }

    if (i == argc)
        return STAT_ARG_ERROR;
    ++i;
    if (i < argc && strcmp(argv[i], "-C") == 0)
    {
        createJob = true;
        ++i;
    }
    else if (i < argc && strcmp(argv[i], "-I") == 0)
    {
        serialJob = true;
        ++i;
    }
    if (statArgs->pystackNativeMode == STAT_PYSTACK_PYTHON_AND_NATIVE &&
        statArgs->daemonBackend != STAT_DAEMON_BACKEND_PYSTACK)
    {
        statFrontEnd->printMsg(STAT_ARG_ERROR, __FILE__, __LINE__, "--native requires --pystack or --backend pystack\n");
        return STAT_ARG_ERROR;
    }

    if (strcmp(logOutDir, "NULL") != 0 && logType != 0)
    {
        statError = statFrontEnd->startLog(logType, logOutDir);
        if (statError != STAT_OK)
        {
            statFrontEnd->printMsg(statError, __FILE__, __LINE__, "Failed start logging\n");
            return statError;
        }
    }

    if (i == argc - 1 && (createJob == false && serialJob == false))
    {
#ifdef STAT_GDB_BE
        if (statArgs->applicationOption != STAT_GDB_ATTACH && statArgs->applicationOption != STAT_SERIAL_GDB_ATTACH && statArgs->applicationOption != STAT_PYSTACK_ATTACH)
            statArgs->applicationOption = STAT_ATTACH;
#else
        if (statArgs->applicationOption != STAT_PYSTACK_ATTACH)
            statArgs->applicationOption = STAT_ATTACH;
#endif
        remotePid = argv[i++];
        colonPos = remotePid.find_first_of(":");
        if (colonPos != string::npos)
        {
            remoteHost = remotePid.substr(0, colonPos);
            statArgs->remoteNode = strdup(remoteHost.c_str());
            if (statArgs->remoteNode == NULL)
            {
                statFrontEnd->printMsg(STAT_ALLOCATE_ERROR, __FILE__, __LINE__, "Failed to set remote node from %s\n", remotePid.c_str());
                return STAT_ALLOCATE_ERROR;
            }
            statArgs->pid = atoi((remotePid.substr(colonPos + 1, remotePid.length())).c_str());
        }
        else
        {
            statArgs->pid = atoi(remotePid.c_str());
        }
    }
    else if (i < argc && createJob == true)
    {
        statArgs->applicationOption = STAT_LAUNCH;
        for (; i < argc; i++)
            statFrontEnd->addLauncherArgv(argv[i]);
    }
    else if (i < argc && serialJob == true)
    {
        if (statArgs->applicationOption == STAT_GDB_ATTACH || statArgs->daemonBackend == STAT_DAEMON_BACKEND_GDB)
            statArgs->applicationOption = STAT_SERIAL_GDB_ATTACH;
        else if (statArgs->daemonBackend == STAT_DAEMON_BACKEND_PYSTACK)
            statArgs->applicationOption = STAT_SERIAL_PYSTACK_ATTACH;
        else
            statArgs->applicationOption = STAT_SERIAL_ATTACH;
        for (; i < argc; i++)
            statFrontEnd->addSerialProcess(argv[i]);
    }
    else
    {
        return STAT_ARG_ERROR;
    }

    return STAT_OK;
}


//! Sleep for a specified number of seconds
/*
    param sleepTime - the number of seconds to sleep
*/
void mySleep(int sleepTime)
{
    time_t currentTime;
    struct tm *localTime;

    if (sleepTime > 0)
    {
        currentTime = time(NULL);
        localTime = localtime(&currentTime);
        if (localTime == NULL)
            printf("STAT Sleeping for %d seconds... ", sleepTime);
        else
            printf("%s STAT Sleeping for %d seconds... ", asctime(localTime), sleepTime);
        fflush(stdout);
        sleep(sleepTime);
        printf("STAT has awoken\n");
        fflush(stdout);
    }
}
