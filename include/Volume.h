#pragma once

#ifndef VOLUME_H
#define VOLUME_H

#include <limits>

#include "Eigen.h"
typedef unsigned int uint;

class Volume {
   public:
    Volume(Vector3d min_, Vector3d max_, uint dx_ = 10, uint dy_ = 10,
           uint dz_ = 10, uint dim = 1);

    ~Volume();

    inline void computeMinMaxValues(double& minVal, double& maxVal) const {
        minVal = std::numeric_limits<double>::max();
        maxVal = -minVal;
        for (uint i1 = 0; i1 < dx * dy * dz; i1++) {
            if (minVal > vol[i1]) minVal = vol[i1];
            if (maxVal < vol[i1]) maxVal = vol[i1];
        }
    }

    void compute_ddx_dddx();

    void zeroOutMemory();

    inline void set(uint i, double val) {
        if (i >= dx * dy * dz) return;

        if (val > maxValue) maxValue = val;

        if (val < minValue) minValue = val;

        vol[i] = val;
    }

    inline void set(uint x_, uint y_, uint z_, double val) {
        vol[getPosFromTuple(x_, y_, z_)] = val;
    };

    inline double get(uint i) const {
        if (i >= dx * dy * dz) return 0.0;
        return vol[i];
    };

    inline double get(uint x_, uint y_, uint z_) const {
        return vol[getPosFromTuple(x_, y_, z_)];
    };

    inline double get(const Vector3i& pos_) const {
        return (get(pos_[0], pos_[1], pos_[2]));
    }

    inline double posX(int i) const {
        return min[0] + diag[0] * (double(i) * ddx);
    }

    inline double posY(int i) const {
        return min[1] + diag[1] * (double(i) * ddy);
    }

    inline double posZ(int i) const {
        return min[2] + diag[2] * (double(i) * ddz);
    }

    inline Vector3d pos(int i, int j, int k) const {
        Vector3d coord(0, 0, 0);

        coord[0] = min[0] + (max[0] - min[0]) * (double(i) * ddx);
        coord[1] = min[1] + (max[1] - min[1]) * (double(j) * ddy);
        coord[2] = min[2] + (max[2] - min[2]) * (double(k) * ddz);

        return coord;
    }

    double* getData();

    void clean();

    inline uint getDimX() const { return dx; }

    inline uint getDimY() const { return dy; }

    inline uint getDimZ() const { return dz; }

    inline Vector3d getMin() { return min; }
    inline Vector3d getMax() { return max; }

    void SetMin(Vector3d min_);

    void SetMax(Vector3d max_);

    inline uint getPosFromTuple(int x, int y, int z) const {
        return x * dy * dz + y * dz + z;
    }

    Vector3d min, max;

    Vector3d diag;

    double ddx, ddy, ddz;
    double dddx, dddy, dddz;

    uint dx, dy, dz;

    double* vol;

    double maxValue, minValue;

    uint m_dim;

   private:
    inline double vol_access(int x, int y, int z) const {
        return vol[getPosFromTuple(x, y, z)];
    }
};

#endif  // VOLUME_H
