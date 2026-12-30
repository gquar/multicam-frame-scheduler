#pragma once

#include <iosfwd>
#include <optional>
#include <vector>

#include "mfs/scheduler.hpp"

// Decisions as text, one per line, so that C++ and Python can check each other. The
// words of a line are the time, the plan's two numbers, and the chosen camera, followed
// by seven for each camera: newest frame, last result, limit, signal limit, in travel
// direction, signal on, motion. "-" means none. runtime/decisions.py uses the same format.
namespace mfs {

struct TracedDecision {
    Decision decision;
    std::optional<Plan> plan;
};

void write_trace(std::ostream& out, const std::vector<Decision>& decisions,
                 const std::optional<Plan>& plan);

// Throws std::runtime_error for a line that doesn't fit the format.
std::vector<TracedDecision> read_trace(std::istream& in);

}  // namespace mfs
