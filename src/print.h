#ifndef PRINT_H
#define PRINT_H

#include <iostream>

template <typename... Args> void println(const Args&... args)
{
  (std::cout << ... << args) << "\n";
}

#endif
