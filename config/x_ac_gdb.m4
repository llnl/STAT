AC_DEFUN([X_AC_GDB], [
  AM_CONDITIONAL([ENABLE_GDB], false)
  AC_ARG_ENABLE(gdb,
    [AS_HELP_STRING([--enable-gdb],[Enable to include GDB BE prototype])],
    [ENABLE_GDB="yes"
      AM_CONDITIONAL([ENABLE_GDB], true)
    ]
  )

  AC_ARG_WITH(gdb,
    [AS_HELP_STRING([--with-gdb=path],
      [Use path for gdb backend]
    )],
    [withgdb="$withval"
      AM_CONDITIONAL([ENABLE_GDB], true)
    ],
    [withgdb=gdb]
  )
  AC_PATH_PROG(gdbcmd,$withgdb,[gdb],/,/usr/local/bin:/usr/bin:/bin/usr/local/bin)

  STAT_TRUSTED_DEBUGGERS=
  AC_ARG_WITH([trusted-debuggers],
    [AS_HELP_STRING([--with-trusted-debuggers=PATHS],
      [additional absolute debugger executable paths for CAP_SYS_PTRACE, separated by commas])],
    [AS_IF([test "x$withval" != xno], [
      AM_COND_IF([ENABLE_GDB], [],
        [AC_MSG_ERROR([--with-trusted-debuggers requires --enable-gdb or --with-gdb=PATH])])
      # Compute-node executables need not exist on the build host.
      AS_CASE([$withval],
        [/*], [],
        [AC_MSG_ERROR([--with-trusted-debuggers requires absolute paths])])
      AS_CASE([$withval],
        [*,|*,[[!/]]*|*[[!a-zA-Z0-9_./,+-]]*],
        [AC_MSG_ERROR([expected comma-separated absolute debugger paths without spaces])])
      STAT_TRUSTED_DEBUGGERS=$withval
    ])])
  AC_SUBST([STAT_TRUSTED_DEBUGGERS])
])
