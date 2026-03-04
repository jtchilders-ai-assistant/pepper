// This file is part of the portable parton-level event generator Pepper.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.
//
// SPDX-FileCopyrightText: © 2022 Enrico Bothmann <enrico.bothmann@cern.ch>
// SPDX-FileCopyrightText: © 2023 Taylor Childers
// SPDX-FileCopyrightText: © 2025 Carla Lopez
//
// SPDX-License-Identifier: GPL-3.0-or-later

#include "timing.h"

#if PEPPER_TIMING_ENABLED

#include "core/tree.h"

#include <algorithm>
#include <cassert>
#include <iomanip>

using namespace Timing;

namespace Timing {
namespace detail {

using Duration_tree = core::Tree<std::pair<Task, double>>;
Duration_tree durations;
bool initialised {false};

// Helper function to sort durations in the tree
bool descending_by_duration(const std::pair<Task, double>& left,
                            const std::pair<Task, double>& right)
{
  return left.second >= right.second;
}

std::string to_string(Task t)
{
  switch (t) {
  case Task::Pepper:
    return "Total";
  case Task::Initialisation:
    return "Initialisation";
  case Task::Optimisation:
    return "Optimisation";
  case Task::Unweighting_setup:
    return "Unweighting setup";
  case Task::Event_generation:
    return "Event generation";
  case Task::Phase_space:
    return "Phase space";
  case Task::Cuts:
    return "Cuts";
  case Task::Chili_outlier_filter:
    return "Chili outliers filter";
  case Task::Momenta_and_weights:
    return "Fill momenta and weights";
  case Task::Update_weights:
    return "Update weights";
  case Task::Output:
    return "Output";
  case Task::Filter_nonzero_events:
    return "Filter non-zero events";
  case Task::Pull_nonzero_events:
    return "Pull non-zero events";
  case Task::Hdf5_write:
    return "HDF5 write";
  case Task::Recursion:
    return "Recursion";
  case Task::Momenta_preparation:
    return "Momenta preparation";
  case Task::Currents_preparation:
    return "Currents preparation";
  case Task::Internal_currents_reset:
    return "Internal currents reset";
  case Task::Internal_particle_information_reset:
    return "Internal particle information reset";
  case Task::Calculate_currents:
    return "Calculate currents";
  case Task::ME_reset:
    return "ME reset";
  case Task::ME_update:
    return "ME update";
  case Task::ME2_update:
    return "ME2 update";
  case Task::External_states_construction:
    return "External state construction";
  case Task::Pdf_and_alpha_s:
    return "PDF and AlphaS evaluation";
  case Task::Pdf:
    return "PDF";
  case Task::Alpha_s:
    return "AlphaS";
  case Task::Rng:
    return "Random number generation";
  case Task::Hdf5_open:
    return "HDF5 open";
  case Task::Hdf5_init:
    return "HDF5 init";
  case Task::Hdf5_close:
    return "HDF5 close";
  case Task::Hdf5_phase_space_points_open:
    return "HDF5 open phase-space points";
  case Task::Pyper:
    return "Pyper";
  case Task::Pyper_initialisation:
    return "Pyper initialisation";
  case Task::Pyper_rng:
    return "Pyper random numbers insertion";
  }
  assert(false);
  return "Unknown";
}

// Helper function to determine the maximum width needed to print a column
// of all duration labels
int max_label_column_width(Duration_tree::Const_iterator& tree)
{
  int w {0};
  for (Duration_tree::Const_iterator i = tree.begin(); i != tree.end(); ++i) {
    w = std::max(w, static_cast<int>(to_string(i->first).size() + i.level()));
    w = std::max(w, max_label_column_width(i));
  }
  return w;
}

// Helper function to print all durations in (human-readable) CSV format
void print_duration(std::ostream& out, int label_column_width, double total,
                    Duration_tree::Const_iterator& tree)
{
   // a tree iterator can check itself for its end
   for (Duration_tree::Const_iterator i = tree.begin();
        i != tree.end(); ++i)
   {
    std::string label;
    // add label indentation denoting the nesting level
    for (size_t j {1}; j < i.level(); ++j)
      label += " ";
    // add separator and print
    label += to_string(i->first) + ",";
    out << std::left << std::setw(label_column_width) << label << " ";
    // print duration
    out << std::setprecision(3) << std::scientific
        << i->second << std::setw(4) << "," << " ";
    // print relative duration as a percentage of the total
    out << std::fixed << std::setprecision(2) << std::setw(18) << std::internal
        << i->second / total * 100 << ", ";
    // print this task's and parent task's IDs
    out << std::setw(7) << std::right << static_cast<int>(i->first) << ", ";
    if (i == detail::durations.begin()) {
      out << std::setw(9) << std::right << static_cast<int>(i->first) << '\n';
    }
    else {
      out << std::setw(9) << std::right
          << static_cast<int>(i.out()->first) << '\n';
    }

    print_duration(out, label_column_width, total, i);
   }
}

}; // namespace detail
}; // namespace Timing

using namespace Timing::detail;

void Timing::initialise()
{
  // insert root node
  durations.insert(std::make_pair(Task::Pepper, 0.0));
  initialised = true;
}

void Timing::finalise(double duration)
{
  if (!initialised)
    return;
  // insert total time into root node
  durations.begin()->second = duration;
}

void Timing::register_duration(const std::vector<Task>& labels, double duration)
{
  if (!initialised)
    return;
  Duration_tree::Iterator parent {durations.begin()};
  for (const auto& label : labels) {
    // find child with this label
    auto child_it = std::find_if(parent.begin(), parent.end(),
                                 [&label](std::pair<Task, double> const& elem) {
                                   return elem.first == label;
                                 });
    // the (new) child is the parent for the next iteration
    if (child_it == parent.end()) {
      parent =
          parent.insert(std::make_pair(label, 0.0), descending_by_duration);
    }
    else {
      parent = child_it;
    }
  }
  // Update duration in leaf node and reinsert it to make sure its sorted right.
  parent->second = duration;
  parent.out().reinsert(parent, descending_by_duration);
}

void Timing::print_durations(std::ostream& out)
{
  if (!initialised)
    return;
  // determine maximum label column width
  int label_column_width {max_label_column_width(
      static_cast<Duration_tree::Const_iterator>(detail::durations))};

  // print header
  out << std::left << std::setw(label_column_width) << "Task,"
      << " Duration [s],"
      << " Ratio of Total [%],"
      << " Self ID, Parent ID\n";

  auto it = detail::durations.begin();

  // determine total duration
  const auto total = it->second;

  // now print all durations, iterating through the tree
  print_duration(out, label_column_width, total,
                 static_cast<Duration_tree::Const_iterator>(detail::durations));
}

#endif
