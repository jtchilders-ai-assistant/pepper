// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "utilities.h"
#include <algorithm>

#include "src/compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include <rapidfuzz/fuzz.hpp>
PEPPER_SUPPRESS_WARNINGS_POP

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

bool case_insensitive_contains(const string& str, const string& part)
{
  const auto it {search(str.cbegin(), str.cend(), part.cbegin(), part.cend(),
                        [](char a, char b) { return tolower(a) == tolower(b); })};
  return it != str.cend();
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

bool case_insensitive_equal(string_view lhs, string_view rhs)
{
  return equal(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(),
               [](char a, char b) { return tolower(a) == tolower(b); });
}

// cf. https://stackoverflow.com/a/217605
void ltrim(std::string& s)
{
  s.erase(s.begin(), std::find_if(s.begin(), s.end(), [](unsigned char ch) {
            return !std::isspace(ch);
          }));
}

void rtrim(std::string& s)
{
  s.erase(std::find_if(s.rbegin(), s.rend(),
                       [](unsigned char ch) { return !std::isspace(ch); })
              .base(),
          s.end());
}

// trim from both ends (in place)
void trim(std::string& s)
{
  rtrim(s);
  ltrim(s);
}

bool contains_space(const std::string& s)
{
  return std::find_if(s.begin(), s.end(), [](unsigned char c) {
           return std::isspace(c);
         }) != s.end();
}

bool contains_underscore(const std::string& s)
{
  return std::find(s.begin(), s.end(), '_') != s.end();
}

bool contains_path_separator(const std::string& s)
{
  return std::find(s.begin(), s.end(), '/') != s.end();
}

bool contains_extension_separator(const std::string& s)
{
  return std::find(s.begin(), s.end(), '.') != s.end();
}

bool contains_flavour_in_out_separator(const std::string& s)
{
  return ((s.find("__") != std::string::npos) ||
          (s.find("->") != std::string::npos));
}

std::string to_lowercase(std::string s)
{
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}

std::string to_lowercase(std::string_view sv)
{
  std::string s {sv};
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}

// Adapted from the example given at
// https://github.com/rapidfuzz/rapidfuzz-cpp
std::optional<std::pair<std::string, double>>
best_fuzzy_match(const std::string& query,
                 const std::vector<std::string>& choices, double score_cutoff)
{
  bool match_found = false;
  double best_score = score_cutoff;
  std::string best_match;

  rapidfuzz::fuzz::CachedRatio<std::string::value_type> scorer(query);

  for (const auto& choice : choices) {
    double score = scorer.similarity(choice, best_score);

    if (score >= best_score) {
      match_found = true;
      best_score = score;
      best_match = choice;
    }
  }

  if (!match_found) {
    return nullopt;
  }

  return std::make_pair(best_match, best_score);
}
