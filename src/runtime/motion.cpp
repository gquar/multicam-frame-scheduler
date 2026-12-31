#include "mfs/motion.hpp"

#include <algorithm>

namespace mfs {

constexpr double kStillBelow = 0.5;  // the same as in simulator/motion.py

double moved_share(const MotionField& field) {
    if (field.vectors.empty()) {
        return 0;
    }
    const auto moved =
        std::count_if(field.vectors.begin(), field.vectors.end(),
                      [](const MotionVector& each) { return each.dx != 0 || each.dy != 0; });
    return static_cast<double>(moved) / static_cast<double>(field.vectors.size());
}

std::vector<double> motion_urgency(const std::vector<double>& moved_shares) {
    const auto still = std::count_if(moved_shares.begin(), moved_shares.end(),
                                     [](double share) { return share < kStillBelow; });
    if (2 * still > static_cast<std::ptrdiff_t>(moved_shares.size())) {
        return moved_shares;
    }
    return std::vector<double>(moved_shares.size(), 0.0);
}

}  // namespace mfs
