// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Max Knobbe
// SPDX-FileCopyrightText: © 2023 Taylor Childers
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "settings.h"

#include "pepper/config.h"

#include "mpi.h"
#include "paths.h"
#include "system.h"
#include "utilities.h"
#include "kokkos.h"

#include <filesystem>
#include <mini/ini.h>
#include <string>

namespace fs = std::filesystem;

Settings::Settings()
{
  data_path = fs::path {PEPPER_INSTALL_DATADIR} / "data";
#ifdef PEPPER_BUILD_PROCDATADIR
  if (!fs::exists(fs::path {PEPPER_INSTALL_DATADIR} / "data")) {
    data_path = fs::path {PEPPER_BUILD_PROCDATADIR};
  }
#endif
  data_path = get_environment_variable("PEPPER_DATA_PATH", data_path);
  device_id_spec = get_environment_variable("PEPPER_DEVICE_ID", "-1");
}

void Settings::resolve_device_specific_settings()
{
  if (Pepper_kokkos::device_id() == -1)
  {
    if (cpu_batch_size != -1)
      batch_size = cpu_batch_size;
  }
  else
  {
    if (gpu_batch_size != -1)
      batch_size = gpu_batch_size;
  }
}

void Settings::mpi_sync()
{
  Mpi::cast_serializable(*this);
}

void Settings::resolve_mpi_rank_dependent_settings()
{
  // evaluate device_id_spec to determine device_id,
  // which, depending on the format given by the user,
  // can depend on the MPI rank
  std::vector<std::string> components {split(device_id_spec, ':')};
  switch (components.size()) {
  case 1:
    // the user wants to use the default behaviour ("-1") or an explicit
    // constant device ID (any non-negative integer)
    device_id = std::stoi(components[0]);
    break;
  case 2:
  case 3:
    const int increment {components.size() == 3 ? std::stoi(components[2]) : 1};
    device_id = std::stoi(components[0]) +
                (Mpi::rank() * increment) % std::stoi(components[1]);
    break;
  }
}
