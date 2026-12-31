/*
 * This file is part of the portable parton-level event generator Pepper.
 * Please respect the MCnet academic usage guidelines, see GUIDELINES.
 *
 * SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#ifndef PEPPER_CEREAL_FILESYSTEM_H
#define PEPPER_CEREAL_FILESYSTEM_H

// The cereal library does not provide serialization for std::filesystem::path,
// hence we add this here.

#include <filesystem>

// Cf. https://stackoverflow.com/questions/67291931/serializing-a-mapfspath-fspath
namespace std {
namespace filesystem {
template <class Archive>
void CEREAL_LOAD_MINIMAL_FUNCTION_NAME(const Archive&, path& out,
                                       const string& in)
{
  out = in;
}

template <class Archive>
string CEREAL_SAVE_MINIMAL_FUNCTION_NAME(const Archive&, const path& p)
{
  return p.string();
}
} // namespace filesystem
} // namespace std

#endif
