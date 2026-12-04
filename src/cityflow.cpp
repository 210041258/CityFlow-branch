#include "engine/engine.h"
#include "engine/archive.h"

#include "pybind11/pybind11.h"
#include "pybind11/stl.h"

namespace py = pybind11;

PYBIND11_MODULE(cityflow, m) {
    m.doc() = R"doc(
CityFlow — a multi-agent reinforcement learning environment for
city-wide traffic signal control.

The primary entry point is :class:`Engine`, which drives the simulation
forward one fixed timestep at a time. Snapshots of engine state are
captured with :meth:`Engine.snapshot` and restored with
:meth:`Engine.load`; they can also be persisted to disk via
:class:`Archive`.

Example
-------
    >>> eng = cityflow.Engine("config.json", thread_num=4)
    >>> for _ in range(3600):
    ...     eng.next_step()
    >>> len(eng.get_vehicles())
    42
)doc";


    py::register_exception<CityFlow::JsonFormatError>(m, "JsonFormatError");
    py::register_exception<CityFlow::JsonMemberMiss>(m, "JsonMemberMiss");
    py::register_exception<CityFlow::JsonTypeError>(m, "JsonTypeError");

    py::class_<CityFlow::Engine>(m, "Engine", R"doc(
The CityFlow simulation engine.

Construct with the path to a config JSON. ``thread_num`` selects how many
C++ worker threads the engine uses internally; it does **not** affect the
Python interpreter and can be larger than the number of available cores
without hurting correctness.

Heavy methods (:meth:`next_step`, :meth:`reset`, :meth:`snapshot`,
:meth:`load`, :meth:`load_from_file`) release the GIL while they run, so
other Python threads can make progress during long simulations.
)doc")
        .def(py::init<const std::string &, int>(),
             py::arg("config_file"),
             py::arg("thread_num") = 1,
             R"doc(
Load a road network, flow, and configuration from ``config_file``.

Parameters
----------
config_file : str
    Path to a CityFlow config JSON.
thread_num : int, default 1
    Number of internal C++ worker threads. Must be >= 1.

Raises
------
JsonFormatError
    The config file is not valid JSON.
JsonMemberMiss
    A required key is missing from the config.
JsonTypeError
    A config value has the wrong type.
)doc")

        .def("next_step",
             &CityFlow::Engine::nextStep,
             py::call_guard<py::gil_scoped_release>(),
             "Advance the simulation by one fixed timestep.")

        .def("get_vehicle_count",
             &CityFlow::Engine::getVehicleCount,
             "Return the number of vehicles currently running (not waiting).")
        .def("get_vehicles",
             &CityFlow::Engine::getVehicles,
             py::arg("include_waiting") = false,
             R"doc(
Return the IDs of vehicles on the network.

Parameters
----------
include_waiting : bool, default False
    If True, also include vehicles that have not yet entered the network.
)doc")
        .def("get_vehicle_speed",
             &CityFlow::Engine::getVehicleSpeed,
             "Return a dict mapping running vehicle ID to current speed (m/s).")
        .def("get_vehicle_distance",
             &CityFlow::Engine::getVehicleDistance,
             "Return a dict mapping running vehicle ID to distance travelled (m).")
        .def("get_vehicle_info",
             &CityFlow::Engine::getVehicleInfo,
             py::arg("vehicle_id"),
             "Return a dict of attributes for ``vehicle_id``.")
        .def("get_leader",
             &CityFlow::Engine::getLeader,
             py::arg("vehicle_id"),
             "Return the ID of the vehicle immediately ahead of ``vehicle_id``, "
             "or an empty string if none is within perception range.")

        .def("get_lane_vehicle_count",
             &CityFlow::Engine::getLaneVehicleCount,
             "Return a dict mapping lane ID to number of vehicles on that lane.")
        .def("get_lane_waiting_vehicle_count",
             &CityFlow::Engine::getLaneWaitingVehicleCount,
             "Return a dict mapping lane ID to number of waiting vehicles.")
        .def("get_lane_vehicles",
             &CityFlow::Engine::getLaneVehicles,
             "Return a dict mapping lane ID to the list of vehicle IDs on it.")

        .def("get_current_time",
             &CityFlow::Engine::getCurrentTime,
             "Return the elapsed simulation time in seconds.")
        .def("get_average_travel_time",
             &CityFlow::Engine::getAverageTravelTime,
             "Return the average travel time (s) across vehicles that have "
             "finished their trip so far.")

        // ---- control ----------------------------------------------------
        .def("set_tl_phase",
             &CityFlow::Engine::setTrafficLightPhase,
             py::arg("intersection_id"),
             py::arg("phase_id"),
             "Set the active signal phase for ``intersection_id``.")
        .def("set_vehicle_speed",
             &CityFlow::Engine::setVehicleSpeed,
             py::arg("vehicle_id"),
             py::arg("speed"),
             "Override ``vehicle_id``'s speed for the next step. The override "
             "is consumed by :meth:`next_step`.")
        .def("set_vehicle_route",
             &CityFlow::Engine::setRoute,
             py::arg("vehicle_id"),
             py::arg("route"),
             R"doc(
Replan ``vehicle_id``'s route through the given anchor roads.

Parameters
----------
vehicle_id : str
    The vehicle whose route will be updated. Must be on a lane (not a
    lane link).
route : list[str]
    Anchor road IDs. The engine fills in the shortest path between
    consecutive anchors.

Returns
-------
bool
    True if the route was accepted, False if it would strand the
    vehicle mid-link or the anchors are unreachable.
)doc")

        .def("set_replay_file",
             &CityFlow::Engine::setReplayLogFile,
             py::arg("replay_file"),
             "Set the file path that replay records are written to.")
        .def("set_save_replay",
             &CityFlow::Engine::setSaveReplay,
             py::arg("open"),
             "Enable or disable writing of the replay log.")

        .def("set_random_seed",
             &CityFlow::Engine::setRandomSeed,
             py::arg("seed"),
             "Seed the internal RNG. Does not rewind simulation state.")
        .def("reset",
             &CityFlow::Engine::reset,
             py::arg("reset_random_seed") = false,
             py::call_guard<py::gil_scoped_release>(),
             R"doc(
Rewind the simulation to time 0.

Parameters
----------
reset_random_seed : bool, default False
    If True, also re-seed the engine RNG from the system entropy source.
    If False, the RNG continues from its current state, so a ``reset()``
    followed by the same sequence of :meth:`next_step` calls will
    reproduce the previous run.
)doc")

        .def("snapshot",
             &CityFlow::Engine::snapshot,
             py::call_guard<py::gil_scoped_release>(),
             "Capture the current engine state as an :class:`Archive`. "
             "The snapshot is a deep copy; later steps do not affect it.")
        .def("load",
             &CityFlow::Engine::load,
             py::arg("archive"),
             py::call_guard<py::gil_scoped_release>(),
             "Restore engine state from ``archive``. The archive is unchanged "
             "and may be loaded repeatedly.")
        .def("load_from_file",
             &CityFlow::Engine::loadFromFile,
             py::arg("path"),
             py::call_guard<py::gil_scoped_release>(),
             "Restore engine state from a file previously written by "
             ":meth:`Archive.dump`. Raises ``FileNotFoundError`` if ``path`` "
             "does not exist and :class:`JsonFormatError` if it is not a "
             "valid archive.")

        .def("push_vehicle",
             py::overload_cast<
                 const std::map<std::string, double> &,
                 const std::vector<std::string> &>(
                 &CityFlow::Engine::pushVehicle),
             py::arg("attributes"),
             py::arg("route"),
             R"doc(
Inject a vehicle into the network at the start of ``route``.

Parameters
----------
attributes : dict[str, float]
    Physical attributes (``"speed"``, ``"length"``, ``"width"``,
    ``"maxPosAcc"``, ``"maxNegAcc"``, ``"usualPosAcc"``,
    ``"usualNegAcc"``, ``"minGap"``, ``"headwayTime"``).
route : list[str]
    Road IDs the vehicle must traverse, in order.

Returns
-------
bool
    True if the vehicle was accepted for injection on the next step.
)doc");


    py::class_<CityFlow::Archive>(m, "Archive", R"doc(
An opaque snapshot of :class:`Engine` state.

Create one with :meth:`Engine.snapshot`, or by constructing an
:class:`Archive` directly from an engine::

    archive = cityflow.Archive(engine)
    archive.dump("checkpoint.json")

Archives are picklable and round-trip cleanly through
:meth:`Engine.load`.
)doc")
        .def(py::init<const CityFlow::Engine &>(),
             py::arg("engine"),
             "Capture a snapshot of ``engine``. The snapshot is independent "
             "of the source engine and survives its destruction.")
        .def("dump",
             &CityFlow::Archive::dump,
             py::arg("path"),
             "Serialize the archive to ``path`` as JSON. The file is "
             "overwritten if it exists.")
        .def("__repr__",
             [](const CityFlow::Archive &) {
                 return "<cityflow.Archive>";
             });

#ifdef VERSION
    m.attr("__version__") = VERSION;
#else
    m.attr("__version__") = "dev";
#endif
}
