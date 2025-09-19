// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#define DOCTEST_CONFIG_IMPLEMENT
#define DOCTEST_CONFIG_NO_UNPREFIXED_OPTIONS
#include "tests.h"
#include "src/kokkos.h"
#include "src/mpi.h"
#include "src/settings_reader.h"

// See https://github.com/doctest/doctest/blob/master/doc/markdown/commandline.md
class dt_removed {
  std::vector<char*> vec;

public:
  dt_removed(char** argv_in)
  {
    for (; *argv_in; ++argv_in)
      if (strncmp(*argv_in, "--dt-", strlen("--dt-")) != 0)
        vec.push_back(*argv_in);
    vec.push_back(NULL);
  }
  int argc() { return static_cast<int>(vec.size()) - 1; }
  char** argv() { return &vec[0]; }
};

int main(int argc, char** argv)
{
  Mpi::initialise_and_register_finalise();
  doctest::Context context(argc, argv);
  dt_removed args(argv);
  settings.msg_verbosity = Msg::Verbosity::warn;
  settings.process_specs = {"d u -> d u"};
  Settings_reader reader;
  reader.set_explicit_mc_target_required(false);
  reader.read(settings, args.argc(), args.argv());
  Msg::configure(settings);
  Pepper_kokkos::initialise_and_register_finalise(settings, argc, argv);
  auto& smprops = sm_properties::getInstance();
  settings.model_params.ew_scheme = 1;
  settings.model_params.alpha_em = 1.0 / 128.802223295;
  smprops.configure(settings);  
  settings.resolve_device_specific_settings();
  const int result {context.run()};
  return result;
}
