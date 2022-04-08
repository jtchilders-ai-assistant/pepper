#ifndef PRINT_H
#define PRINT_H

#include <iostream>
#include <map>
#include <vector>

struct Settings;

namespace Msg {

enum class Verbosity {
  error,   // errors only
  warn,    // additionally, warnings
  info,    // additionally, some useful status updates and final run stats
  verbose, // additionally, lots of only occasionally relevant information
  debug    // additionally, information only relevant for debugging
};

inline Verbosity verbosity {Verbosity::info};
inline bool coloured {true};

void configure(const Settings&);

} // namespace Msg

#define RESET "\033[0m"
#define RED "\033[31m"
#define YELLOW "\033[33m"
#define BLUE "\033[34m"
#define MAGENTA "\033[35m"

// Define a VAR function to print the name and the value of a single
// variable. This is not bound to a specific verbosity and can thus be used to
// quickly print extra information during development. A VAR statement should
// never appear in code on a production branch.
#define VAR(a)                                                                 \
  do {                                                                         \
    println(BLUE, "[VAR] ", RESET, #a, " = ", (a));                            \
  } while (false)

#define ERROR(...)                                                             \
  do {                                                                         \
    println(RED, "ERROR: ", RESET, __VA_ARGS__);                               \
  } while (false)

#define WARN(...)                                                              \
  do {                                                                         \
    if (Msg::verbosity >= Msg::Verbosity::warn)                                \
      println(YELLOW, "WARNING: ", RESET, __VA_ARGS__);                        \
  } while (false)

#define INFO(...)                                                              \
  do {                                                                         \
    if (Msg::verbosity >= Msg::Verbosity::info)                                \
      println(__VA_ARGS__);                                                    \
  } while (false)

#define VERBOSE(...)                                                           \
  do {                                                                         \
    if (Msg::verbosity >= Msg::Verbosity::verbose)                             \
      println(__VA_ARGS__);                                                    \
  } while (false)

#define DEBUG(...)                                                             \
  do {                                                                         \
    if (Msg::verbosity >= Msg::Verbosity::debug)                               \
      println(MAGENTA, "[DEBUG] ", RESET, __VA_ARGS__);                        \
  } while (false)

// Cf. https://cppbyexample.com/print_std_containers.html
template <typename T>
std::ostream& operator<<(std::ostream& o, const std::vector<T>& v)
{
  o << "[";
  if (v.empty()) {
    o << "]";
    return o;
  }
  // For every item except the last write "Item, "
  for (auto it = v.begin(); it != --v.end(); it++) {
    o << *it << ", ";
  }
  // Write out the last item
  o << v.back() << "]";
  return o;
}

template <typename T, size_t Size>
std::ostream& operator<<(std::ostream& o, const std::array<T, Size>& v)
{
  o << "[";
  if (v.empty()) {
    o << "]";
    return o;
  }
  // For every item except the last write "Item, "
  for (auto it = v.begin(); it + 1 != v.end(); it++) {
    o << *it << ", ";
  }
  // Write out the last item
  o << v.back() << "]";
  return o;
}

template <typename KeyT, typename ValueT>
std::ostream& operator<<(std::ostream& o, const std::map<KeyT, ValueT>& m)
{
  o << "{";
  if (m.empty()) {
    o << "}";
    return o;
  }
  // For every pair except the last write "Key: Value, "
  for (auto it = m.begin(); it != --m.end(); it++) {
    const auto& [key, value] = *it;
    o << key << ": " << value << ", ";
  }
  // Write out the last item
  const auto& [key, value] = *--m.end();
  o << key << ": " << value << "}";
  return o;
}

// Cf. https://cppbyexample.com/just_print.html
template <typename... Args> void print(const Args&... args)
{
  (std::cerr << ... << args);
}

template <typename... Args> void println(const Args&... args)
{
  (std::cerr << ... << args) << "\n";
}

#endif
