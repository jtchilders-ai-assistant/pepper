#include "timing.h"

#if PEPPER_TIMING_ENABLED

#include "print.h"
#include "tree/tree.h"
#include <iomanip>

using namespace Timing;

namespace Timing {
namespace detail {
using Duration_tree = tree<std::pair<std::string, double>>;
Duration_tree durations;
}; // namespace detail
}; // namespace Timing

using namespace Timing::detail;

void Timing::initialise()
{
  // insert root node
  durations.insert(durations.begin(), std::make_pair("Total", 0.0));
}

void Timing::finalise(double duration)
{
  // insert total time into root node
  durations.begin()->second = duration;
}

void Timing::register_duration(const std::vector<std::string>& labels,
                               double duration)
{
  Duration_tree::iterator parent {durations.begin()};
  for (const auto& label : labels) {
    // find child with this label
    auto child_it =
        std::find_if(parent.begin(), parent.end(),
                     [&label](std::pair<std::string, double> const& elem) {
                       return elem.first == label;
                     });
    // the (new) child is the parent for the next iteration
    if (child_it == parent.end()) {
      parent = durations.append_child(parent, std::make_pair(label, 0.0));
    }
    else {
      parent = child_it;
    }
  }
  // insert duration in leaf node
  parent->second = duration;
}

void Timing::print_durations(std::ostream& out)
{
  // determine maximum label column width
  int label_column_width {0};
  for (auto it = detail::durations.begin(); it != detail::durations.end();
       it++) {
    int width {static_cast<int>(it->first.size())};
    for (int i = 0; i < detail::Duration_tree::depth(it); ++i)
      width += 1;
    label_column_width = std::max(label_column_width, width);
  }
  // add one for the seperator (",")
  label_column_width += 1;

  // print header
  out << std::left;
  out << std::setw(label_column_width) << "Task,"
      << " Duration [s],"
      << " Ratio of Total [%]\n";

  auto it = detail::durations.begin();

  // determine total duration
  const auto total = it->second;

  // sort entire tree by duration
  detail::durations.sort(
      it.begin(), it.end(),
      [](const auto& left, const auto& right) {
        return left.second >= right.second;
      },
      true);

  // now print all durations, iterating through the tree
  for (; it != detail::durations.end(); it++) {
    std::string label;
    // add label indentation denoting the nesting level
    for (int i {0}; i < detail::Duration_tree::depth(it); ++i)
      label += " ";
    // add separator and print
    label += it->first + ",";
    out << std::left << std::setw(label_column_width) << label << " ";
    // print duration
    out << std::setprecision(3) << std::scientific
        << it->second << std::setw(4) << "," << " ";
    // print relative duration as a percentage of the total
    out << std::fixed << std::setprecision(2) << std::setw(6) << std::internal
        << it->second / total * 100 << '\n';
  }
}

#endif
