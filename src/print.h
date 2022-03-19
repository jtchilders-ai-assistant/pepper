#ifndef PRINT_H
#define PRINT_H

#include <iostream>

template <typename... Args> void println(const Args&... args)
{
  (std::cerr << ... << args) << "\n";
}

// Define a VAR function to print the name and the value of a single
// variable.
#ifdef NDEBUG
#define VAR(a) ((void)0)
#else
#define VAR(a)                                                                 \
  do {                                                                         \
    std::cerr << "DEBUG: " << #a " = " << (a) << std::endl;                    \
  } while (false)
#endif
#endif
