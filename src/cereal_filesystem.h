// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2025 The Pepper Collaboration
// Pepper is licensed under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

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
