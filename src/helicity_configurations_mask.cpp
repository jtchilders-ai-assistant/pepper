#include "helicity_configurations_mask.h"
#include "event_data.h"
#include "helicity_configurations.h"
#include "print.h"
#include <iomanip>

void Helicity_configurations_mask::update(Event_data& evt) const
{
  evt.active_hels().clear();
  for (size_t i {0}; i < mask.size(); i++) {
    if (mask[i]) {
      evt.active_hels().push_back(i);
    }
  }
  evt.set_n_active_helicities(mask.size() - n_disabled);
  evt.push_active_helicities_to_device();
}

void Helicity_configurations_mask::debug_enabled_helicities(
    const Event_data& evt) const
{
  if (Msg::verbosity < Msg::Verbosity::debug)
    return;
  DEBUG("Enabled helicity configurations:");
  for (size_t i {0}; i < mask.size(); ++i) {
    print(MARK_DEBUG, " - ", std::setw(3), i, " (");
    for (int p {0}; p < evt.n_ptcl(); ++p) {
      print(calculate_helicity(i, p));
    }
    println(") = ", mask[i]);
  }
  DEBUG(mask.size() - n_disabled, " of ", mask.size(),
        " helicities are active.");
}
