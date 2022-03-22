#ifndef PRINT_H
#define PRINT_H

#include <iostream>
#include <map>
#include <vector>

// Define a VAR function to print the name and the value of a single
// variable.
#ifdef NDEBUG
#define VAR(a) ((void)0)
#else
#define VAR(a)                                                                 \
  do {                                                                         \
    std::cerr << "[DEBUG] " << #a " = " << (a) << '\n';                        \
  } while (false)
#endif
#endif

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
