// Native OpenVDB C bridge for Agent3D (14.24).
// Writes/reads true binary OpenVDB .vdb FloatGrid files using libopenvdb.

#include <openvdb/openvdb.h>
#include <openvdb/io/File.h>
#include <openvdb/tools/Interpolation.h>

#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

void ensure_init() {
    static std::once_flag once;
    std::call_once(once, []() { openvdb::initialize(); });
}

openvdb::FloatGrid::Ptr find_float_grid(openvdb::io::File &file, const char *grid_name) {
    if (grid_name && grid_name[0] != '\0') {
        if (!file.hasGrid(grid_name)) return nullptr;
        return openvdb::gridPtrCast<openvdb::FloatGrid>(file.readGrid(grid_name));
    }
    for (auto it = file.beginName(); it != file.endName(); ++it) {
        openvdb::GridBase::Ptr base = file.readGrid(it.gridName());
        if (auto fg = openvdb::gridPtrCast<openvdb::FloatGrid>(base)) {
            return fg;
        }
    }
    return nullptr;
}

} // namespace

extern "C" {

int a3d_vdb_write_float_grid(
    const char *path,
    const char *grid_name,
    float voxel_size,
    const float origin[3],
    const int32_t *coords_ijk,
    const float *values,
    int32_t count
) {
    if (!path || !origin || (count > 0 && (!coords_ijk || !values)) || voxel_size <= 0.f) {
        return -1;
    }
    try {
        ensure_init();
        openvdb::FloatGrid::Ptr grid = openvdb::FloatGrid::create(0.0f);
        grid->setName((grid_name && grid_name[0]) ? grid_name : "density");
        grid->setGridClass(openvdb::GRID_FOG_VOLUME);
        auto xform = openvdb::math::Transform::createLinearTransform(double(voxel_size));
        xform->postTranslate(openvdb::Vec3d(double(origin[0]), double(origin[1]), double(origin[2])));
        grid->setTransform(xform);

        auto accessor = grid->getAccessor();
        for (int32_t idx = 0; idx < count; ++idx) {
            const float v = values[idx];
            if (v != 0.0f) {
                const openvdb::Coord ijk(coords_ijk[idx * 3 + 0], coords_ijk[idx * 3 + 1], coords_ijk[idx * 3 + 2]);
                accessor.setValueOn(ijk, v);
            }
        }
        grid->pruneGrid();
        openvdb::io::File file(path);
        openvdb::GridPtrVec grids;
        grids.push_back(grid);
        file.write(grids);
        file.close();
        return 0;
    } catch (...) {
        return -2;
    }
}

int a3d_vdb_read_info(
    const char *path,
    const char *grid_name,
    float *out_voxel_size,
    float out_origin[3],
    int32_t *out_count
) {
    if (!path || !out_voxel_size || !out_origin || !out_count) {
        return -1;
    }
    try {
        ensure_init();
        openvdb::io::File file(path);
        file.open();
        auto grid = find_float_grid(file, grid_name);
        file.close();
        if (!grid) {
            return -3;
        }
        const auto vs = grid->voxelSize();
        *out_voxel_size = float(vs.x());
        const auto orig = grid->indexToWorld(openvdb::Vec3d(0.0, 0.0, 0.0));
        // The scalar-grid ABI only represents a translation and uniform scale.
        if (!grid->transform().isLinear()) return -5;
        for (int axis = 0; axis < 3; ++axis) {
            openvdb::Vec3d basis(0.0);
            basis[axis] = 1.0;
            const auto delta = grid->indexToWorld(basis) - orig;
            if ((delta - basis * vs.x()).length() > vs.x() * 1e-6) return -5;
        }
        out_origin[0] = float(orig.x());
        out_origin[1] = float(orig.y());
        out_origin[2] = float(orig.z());
        if (grid->activeVoxelCount() > INT32_MAX) return -4;
        *out_count = int32_t(grid->activeVoxelCount());
        return 0;
    } catch (...) {
        return -2;
    }
}

int a3d_vdb_read_voxels(
    const char *path,
    const char *grid_name,
    int32_t *out_coords_ijk,
    float *out_values,
    int32_t capacity
) {
    if (!path || (capacity > 0 && (!out_coords_ijk || !out_values))) {
        return -1;
    }
    try {
        ensure_init();
        openvdb::io::File file(path);
        file.open();
        auto grid = find_float_grid(file, grid_name);
        file.close();
        if (!grid) {
            return -3;
        }
        // A constant active tile represents many voxels after pruning.
        grid->tree().voxelizeActiveTiles();
        int32_t written = 0;
        for (auto it = grid->cbeginValueOn(); it; ++it) {
            if (written >= capacity) {
                break;
            }
            const auto ijk = it.getCoord();
            out_coords_ijk[written * 3 + 0] = int32_t(ijk.x());
            out_coords_ijk[written * 3 + 1] = int32_t(ijk.y());
            out_coords_ijk[written * 3 + 2] = int32_t(ijk.z());
            out_values[written] = *it;
            ++written;
        }
        return written;
    } catch (...) {
        return -2;
    }
}

int a3d_vdb_sample_world(
    const char *path,
    const char *grid_name,
    const float *points_xyz,
    float *out_values,
    int32_t count
) {
    if (!path || (count > 0 && (!points_xyz || !out_values))) {
        return -1;
    }
    try {
        ensure_init();
        openvdb::io::File file(path);
        file.open();
        auto grid = find_float_grid(file, grid_name);
        file.close();
        if (!grid) {
            return -3;
        }
        openvdb::tools::GridSampler<openvdb::FloatGrid, openvdb::tools::BoxSampler> sampler(*grid);
        for (int32_t i = 0; i < count; ++i) {
            const openvdb::Vec3d ws(
                double(points_xyz[i * 3 + 0]),
                double(points_xyz[i * 3 + 1]),
                double(points_xyz[i * 3 + 2])
            );
            out_values[i] = sampler.wsSample(ws);
        }
        return 0;
    } catch (...) {
        return -2;
    }
}

} // extern "C"
