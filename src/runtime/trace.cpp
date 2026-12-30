#include "mfs/trace.hpp"

#include <istream>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace mfs {

namespace {

void write(std::ostream& out, const std::optional<double>& value) {
    if (value.has_value()) {
        out << ' ' << *value;
    } else {
        out << " -";
    }
}

std::optional<double> parse(const std::string& word) {
    if (word == "-") {
        return std::nullopt;
    }
    return std::stod(word);
}

}  // namespace

void write_trace(std::ostream& out, const std::vector<Decision>& decisions,
                 const std::optional<Plan>& plan) {
    out.precision(std::numeric_limits<double>::max_digits10);  // so nothing is rounded
    for (const Decision& decision : decisions) {
        out << decision.now_ms;
        write(out, plan ? std::optional(plan->usual_ms) : std::nullopt);
        write(out, plan ? std::optional(plan->reserve_ms) : std::nullopt);
        out << ' ' << decision.chosen;
        for (const CameraState& camera : decision.cameras) {
            write(out, camera.newest_ms);
            write(out, camera.last_result_ms);
            write(out, camera.limit_ms);
            write(out, camera.signal_limit_ms);
            out << ' ' << camera.situation.in_travel_direction << ' ' << camera.situation.signal_on
                << ' ' << camera.situation.motion;
        }
        out << '\n';
    }
}

std::vector<TracedDecision> read_trace(std::istream& in) {
    std::vector<TracedDecision> trace;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream words(line);
        std::vector<std::optional<double>> values;
        for (std::string word; words >> word;) {
            values.push_back(parse(word));
        }
        if (values.size() < 4 || (values.size() - 4) % 7 != 0) {
            throw std::runtime_error("not a decision: " + line);
        }
        TracedDecision traced;
        traced.decision.now_ms = values[0].value();
        if (values[1].has_value()) {
            traced.plan = Plan{*values[1], values[2].value()};
        }
        traced.decision.chosen = static_cast<int>(values[3].value());
        for (std::size_t i = 4; i < values.size(); i += 7) {
            CameraState camera;
            camera.newest_ms = values[i];
            camera.last_result_ms = values[i + 1].value();
            camera.limit_ms = values[i + 2].value();
            camera.signal_limit_ms = values[i + 3];
            camera.situation = {values[i + 4].value() != 0, values[i + 5].value() != 0,
                                values[i + 6].value()};
            traced.decision.cameras.push_back(camera);
        }
        trace.push_back(traced);
    }
    return trace;
}

}  // namespace mfs
