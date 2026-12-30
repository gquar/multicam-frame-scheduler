#pragma once

#include <gtest/gtest.h>

#include <cstddef>

#include "mfs/block_matching.hpp"

namespace mfs::testing {

inline void expect_same(const MotionField& expected, const MotionField& actual) {
    ASSERT_EQ(actual.blocks_x, expected.blocks_x);
    ASSERT_EQ(actual.blocks_y, expected.blocks_y);
    ASSERT_EQ(actual.vectors.size(), expected.vectors.size());
    for (std::size_t i = 0; i < expected.vectors.size(); ++i) {
        SCOPED_TRACE(::testing::Message() << "block " << i);
        EXPECT_EQ(actual.vectors[i].dx, expected.vectors[i].dx);
        EXPECT_EQ(actual.vectors[i].dy, expected.vectors[i].dy);
        EXPECT_EQ(actual.vectors[i].score, expected.vectors[i].score);
    }
}

}  // namespace mfs::testing
