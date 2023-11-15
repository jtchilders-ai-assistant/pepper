// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#include "utilities.h"
#include <algorithm>

using namespace std;

bool ends_with(const string& str, const string& end)
{
  if (end.size() > str.size())
    return false;
  return (str.substr(str.size() - end.size()) == end);
}

bool case_insensitive_ends_with(const string& str, const string& end)
{
  if (end.size() > str.size())
    return false;
  return (case_insensitive_equal(str.substr(str.size() - end.size()), end));
}

bool begins_with(const string& str, const string& begin)
{
  if (begin.size() > str.size())
    return false;
  return (str.substr(0, begin.size()) == begin);
}

bool case_insensitive_begins_with(const string& str, const string& begin)
{
  if (begin.size() > str.size())
    return false;
  return (case_insensitive_equal(str.substr(0, begin.size()), begin));
}

size_t replace_all(string& inout, string_view what, string_view with)
{
  size_t count {};
  for (string::size_type pos {};
       inout.npos != (pos = inout.find(what.data(), pos, what.length()));
       pos += with.length(), ++count) {
    inout.replace(pos, what.length(), with.data(), with.length());
  }
  return count;
}

bool case_insensitive_equal(const string& lhs, const string& rhs)
{
  return equal(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(),
               [](char a, char b) { return tolower(a) == tolower(b); });
}
