#include "utilities.h"

bool ends_with(const std::string& str, const std::string& end)
{
  if (end.size() > str.size())
    return false;
  return (str.substr(str.size() - end.size()) == end);
}

std::size_t replace_all(std::string& inout, std::string_view what,
                        std::string_view with)
{
  std::size_t count {};
  for (std::string::size_type pos {};
       inout.npos != (pos = inout.find(what.data(), pos, what.length()));
       pos += with.length(), ++count) {
    inout.replace(pos, what.length(), with.data(), with.length());
  }
  return count;
}
