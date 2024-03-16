// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2024 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_PROCESS_H
#define PEPPER_PROCESS_H

#include <pepper/vec4.h>

#include <experimental/propagate_const>
#include <memory>
#include <string>
#include <vector>

namespace Pepper {

/** \brief Collider process class.
 *
 *  This class represents a single channel, such as "g g -> g g",
 *  or a physics process, such as "p p -> j j".
 */
class Process {
public:
  /** \brief Construct a process given a specification.
   *
   *  Examples for process specifications are "g g -> g g",
   *  "p p -> j j" or "ppjj".
   */
  Process(const std::string& process_spec);

  // dtor, move operations and deleted copy operations, following the pimpl
  // idiom example in
  // https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#i27-for-stable-library-abi-consider-the-pimpl-idiom
  ~Process();
  Process(Process&&) noexcept;
  Process(const Process&) = delete;
  Process& operator=(Process&&) noexcept;
  Process& operator=(const Process&) = delete;

  /** \brief Calculate the matrix element squared for a set of external momenta.
   *
   * The result is usually summed over colors and helicities, but this behaviour
   * might be customized by user settings. The first two momenta are considered
   * to be incoming, while all other momenta are considered to be outgoing. The
   * ordering corresponds to the process specification passed to the
   * constructor.
   */
  double me2(const std::vector<Vec4>& momenta);

private:
  struct Impl;
  std::unique_ptr<Impl> pimpl;
};

} // namespace Pepper

#endif
