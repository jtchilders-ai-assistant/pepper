/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_UTILITIES_H
#define PEPPER_UTILITIES_H

#include <optional>
#include <sstream>
#include <string>
#include <vector>

bool ends_with(const std::string& str, const std::string& end);
bool case_insensitive_ends_with(const std::string& str, const std::string& end);

bool begins_with(const std::string& str, const std::string& begin);
bool case_insensitive_begins_with(const std::string& str, const std::string& begin);

bool case_insensitive_contains(const std::string& str, const std::string& part);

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
} // LCOV_EXCL_LINE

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

bool case_insensitive_equal(std::string_view, std::string_view);

// trim from start (in place)
void ltrim(std::string&);

// trim from end (in place)
void rtrim(std::string&);

// trim from both ends (in place)
void trim(std::string&);

// check if any whitespace is present
bool contains_space(const std::string&);

// check if any underscore is present
bool contains_underscore(const std::string&);

// check if any path separator is present
bool contains_path_separator(const std::string&);

// check if any file extension separator is present
bool contains_extension_separator(const std::string&);

// check if any "__" or "->" separator is present
bool contains_flavour_in_out_separator(const std::string&);

// transform to lower case
std::string to_lowercase(std::string);
std::string to_lowercase(std::string_view);

// determine best fuzzy match for "query" among "choices"
std::optional<std::pair<std::string, double>>
best_fuzzy_match(const std::string& query,
                 const std::vector<std::string>& choices,
                 double score_cutoff = 0.0);

#endif
