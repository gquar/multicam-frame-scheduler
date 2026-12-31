#pragma once

#include <vector>

#include "mfs/block_matching.hpp"

// Turns motion into urgency. simulator/motion.py has the same rule.
namespace mfs {

// The share of the blocks that moved at all, from 0 to 1.
double moved_share(const MotionField& field);

// How urgent motion makes each camera, given how much of its picture moved.
//
// While the car drives, everything seems to move, so motion says nothing about what
// matters. So it only counts while more than half of the cameras are still, meaning
// that less than half of their picture moved. Otherwise returns 0 for every camera.
std::vector<double> motion_urgency(const std::vector<double>& moved_shares);

}  // namespace mfs
