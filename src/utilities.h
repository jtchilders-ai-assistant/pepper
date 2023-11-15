// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_UTILITIES_H
#define PEPPER_UTILITIES_H

#include <sstream>
#include <string>
#include <vector>

bool ends_with(const std::string& str, const std::string& end);
bool case_insensitive_ends_with(const std::string& str, const std::string& end);

bool begins_with(const std::string& str, const std::string& begin);
bool case_insensitive_begins_with(const std::string& str, const std::string& begin);

std::size_t replace_all(std::string& inout, std::string_view what,
                        std::string_view with);

// Cf. https://stackoverflow.com/questions/236129/how-do-i-iterate-over-the-words-of-a-string
template <typename Out> void split(const std::string& s, char delim, Out result)
{
  std::istringstream iss(s);
  std::string item;
  while (std::getline(iss, item, delim)) {
    *result++ = item;
  }
}
inline std::vector<std::string> split(const std::string& s, char delim)
{
  std::vector<std::string> elems;
  split(s, delim, std::back_inserter(elems));
  return elems;
}

// Cf. https://stackoverflow.com/questions/9277906/stdvector-to-string-with-custom-delimiter
template <typename T> std::string join(const T& v, const std::string& delim)
{
  std::ostringstream s;
  for (const auto& i : v) {
    if (&i != &v[0]) {
      s << delim;
    }
    s << i;
  }
  return s.str();
}

bool case_insensitive_equal(const std::string&, const std::string&);

// trim from start (in place)
// cf. https://stackoverflow.com/a/217605
inline void ltrim(std::string &s) {
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), [](unsigned char ch) {
        return !std::isspace(ch);
    }));
}

// trim from end (in place)
inline void rtrim(std::string &s) {
    s.erase(std::find_if(s.rbegin(), s.rend(), [](unsigned char ch) {
        return !std::isspace(ch);
    }).base(), s.end());
}

// trim from both ends (in place)
inline void trim(std::string &s) {
    rtrim(s);
    ltrim(s);
}

inline bool contains_space(const std::string& s)
{
  return std::find_if(s.begin(), s.end(), [](unsigned char c) {
           return std::isspace(c);
         }) != s.end();
}

inline std::string to_lowercase(std::string s)
{
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); }
  );
  return s;
}

#endif
