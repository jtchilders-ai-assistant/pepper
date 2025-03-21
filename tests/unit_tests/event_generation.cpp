#include "src/fill_leading_colour_information.h"
#include "tests.h"

#include "pepper/config.h"

#include "src/generator.h"
#include "src/print.h"
#include "src/process.h"

Settings event_generation_settings()
{
  // Adapt common test settings for event generation tests
  Settings s {settings};
  s.batch_size = 1;
  s.n_batches = 1;
  return s;
}

DOCTEST_TEST_CASE("gggg event generation")
{
  Settings s {event_generation_settings()};
  s.event_output_path = "gggg_event_generation.debug";
  s.process_specs = {"g g -> g g"};
  Generator gen {s, sm};
  gen.generate_batches(s.n_batches);
  const Process& proc {gen.process_group()};
  std::vector<int> colours(proc.n_ptcl(), 0);
  std::vector<int> anticolours(proc.n_ptcl(), 0);
  fill_leading_colour_information(gen.event_data(), 0, proc, colours,
                                  anticolours);
  std::map<int, int> n_colours;
  // check that each colour appears once (we are in the large N_C limit)
  for (auto c : colours)
    ++n_colours[c];
  for (auto& [k, v] : n_colours)
    DOCTEST_CHECK(v == 1);
  // check that each colour is paired with its anticolour
  for (auto c : anticolours)
    --n_colours[c];
  for (auto& [k, v] : n_colours)
    DOCTEST_CHECK(v == 0);
}
