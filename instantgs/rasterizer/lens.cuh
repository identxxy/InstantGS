#pragma once

#include "rasterizer/projection.cuh"

constexpr float kPi = 3.14159265358979f;

// Fisheye (KB4: r = theta (1 + k1 theta^2 + ... + k4 theta^8)) and equirectangular projections, their Jacobians and the
// gradient of the projected covariance. Depth is the range |p|: z does not order what lies beside or behind the camera.

struct LensJacobian
{
	float3 u, v;  // d(pixel x) / d(view position), d(pixel y) / d(view position)
};

struct RadialTerms
{
	float r, d1, d2;  // r(theta), r', r''
};

__device__ __forceinline__ RadialTerms fisheyeRadius(const float th, const ViewIntrinsics& c)
{
	const float t = th * th;
	return {th * (1.0f + t * (c.k1 + t * (c.k2 + t * (c.k3 + t * c.k4)))),
		1.0f + t * (3.0f * c.k1 + t * (5.0f * c.k2 + t * (7.0f * c.k3 + t * 9.0f * c.k4))),
		th * (6.0f * c.k1 + t * (20.0f * c.k2 + t * (42.0f * c.k3 + t * 72.0f * c.k4)))};
}

// The projection is (fx g x, fy g y) with g(rho, z) = r / rho. A = g_rho / rho, B = g_z, A2 = A_rho / rho, Az = A_z = B_rho / rho.
struct FisheyeTerms
{
	float g, A, B, A2, Az, Bz;
};

constexpr float kFisheyeSeriesRatio = 0.15f;

__device__ __forceinline__ FisheyeTerms fisheyeTerms(const float3 p, const ViewIntrinsics& c, float& theta)
{
	const float rho2 = p.x * p.x + p.y * p.y;
	const float rho = sqrtf(rho2);
	theta = atan2f(rho, p.z);
	if (p.z > 0.0f && rho < kFisheyeSeriesRatio * p.z)
	{
		// The closed forms below cancel near the axis: series of atan in a = rho / z.
		const float iz = 1.0f / p.z, iz2 = iz * iz, a2 = rho2 * iz2;
		const float c1 = c.k1 - 1.0f / 3.0f, c2 = 0.2f - c.k1 + c.k2,
			c3 = -1.0f / 7.0f + 14.0f / 15.0f * c.k1 - 5.0f / 3.0f * c.k2 + c.k3;
		return {iz * (1.0f + a2 * (c1 + a2 * (c2 + a2 * c3))),
			iz * iz2 * (2.0f * c1 + a2 * (4.0f * c2 + a2 * 6.0f * c3)),
			-iz2 * (1.0f + a2 * (3.0f * c1 + a2 * (5.0f * c2 + a2 * 7.0f * c3))),
			iz * iz2 * iz2 * (8.0f * c2 + a2 * 24.0f * c3),
			-iz2 * iz2 * (6.0f * c1 + a2 * (20.0f * c2 + a2 * 42.0f * c3)),
			iz * iz2 * (2.0f + a2 * (12.0f * c1 + a2 * (30.0f * c2 + a2 * 56.0f * c3)))};
	}
	const RadialTerms q = fisheyeRadius(theta, c);
	const float i = 1.0f / rho, i2 = i * i, iR2 = 1.0f / (rho2 + p.z * p.z), iR4 = iR2 * iR2;
	const float d1z = q.d1 * p.z;
	return {q.r * i, d1z * iR2 * i2 - q.r * i * i2, -q.d1 * iR2,
		q.d2 * p.z * p.z * iR4 * i * i2 - 2.0f * d1z * iR4 * i2 - 3.0f * d1z * iR2 * i2 * i2 + 3.0f * q.r * i * i2 * i2,
		(2.0f * q.d1 - q.d2 * p.z * i) * iR4, (q.d2 * rho + 2.0f * d1z) * iR4};
}

// Distance from the vertical axis of a panorama, bounded away from the poles where one pixel row is a single point.
constexpr float kPoleRatio = 1.0e-3f;
__device__ __forceinline__ float poleDistance(const float3 p, const float R)
{
	return fmaxf(sqrtf(p.x * p.x + p.z * p.z), kPoleRatio * R);
}

__device__ __forceinline__ bool projectLens(const float3 p, const ViewIntrinsics& c, float2& pixel, LensJacobian& J,
	float& range)
{
	const float R2 = p.x * p.x + p.y * p.y + p.z * p.z;
	range = sqrtf(R2);
	if (!(range > kNearPlane))
		return false;
	if (c.model == Lens::kFisheye)
	{
		float theta;
		const FisheyeTerms f = fisheyeTerms(p, c, theta);
		if (!(theta < c.max_angle))
			return false;
		pixel = {fmaf(c.focal_x * f.g, p.x, c.cx), fmaf(c.focal_y * f.g, p.y, c.cy)};
		const float Ax = f.A * p.x, Ay = f.A * p.y;
		J.u = {c.focal_x * (f.g + Ax * p.x), c.focal_x * Ax * p.y, c.focal_x * f.B * p.x};
		J.v = {c.focal_y * Ax * p.y, c.focal_y * (f.g + Ay * p.y), c.focal_y * f.B * p.y};
		return true;
	}
	const float h = poleDistance(p, range), ih = 1.0f / h, iR2 = 1.0f / R2;
	pixel = {fmaf(c.focal_x, atan2f(p.x, p.z), c.cx), fmaf(c.focal_y, atan2f(p.y, h), c.cy)};
	const float s = c.focal_x * ih * ih, P = p.y * ih * iR2;
	J.u = {s * p.z, 0.0f, -s * p.x};
	J.v = {-c.focal_y * P * p.x, c.focal_y * h * iR2, -c.focal_y * P * p.z};
	return true;
}

__device__ __forceinline__ float3 unprojectLens(const float2 pixel, const float range, const ViewIntrinsics& c)
{
	const float x = (pixel.x - c.cx) / c.focal_x, y = (pixel.y - c.cy) / c.focal_y;
	float s, co;
	if (c.model == Lens::kFisheye)
	{
		const float r = sqrtf(x * x + y * y);
		float th = fminf(r, c.max_angle);
		#pragma unroll
		for (int i = 0; i < 6; ++i)
		{
			const RadialTerms q = fisheyeRadius(th, c);
			th = fminf(fmaxf(th - (q.r - r) / fmaxf(q.d1, 0.05f), 0.0f), c.max_angle);
		}
		sincosf(th, &s, &co);
		const float k = range * (r > 1.0e-6f ? s / r : 1.0f);
		return {k * x, k * y, range * co};
	}
	float sl, cl;
	sincosf(x, &sl, &cl);
	sincosf(y, &s, &co);
	return {range * co * sl, range * s, range * co * cl};
}

// Rows of J in world coordinates and the scaled, rotated axes, as projectCov does for a pinhole.
__device__ __forceinline__ vec3 viewAxis(const float* view, const int k)
{
	return vec3(view[k], view[4 + k], view[8 + k]);
}

__device__ __forceinline__ ProjectedCov projectCovLens(const LensJacobian& J, const vec3 scale, const mat3& R,
	const float* view)
{
	const vec3 X = viewAxis(view, 0), Y = viewAxis(view, 1), Z = viewAxis(view, 2);
	const vec3 T0 = X * J.u.x + Y * J.u.y + Z * J.u.z, T1 = X * J.v.x + Y * J.v.y + Z * J.v.z;
	return {T0, T1, projectAxis(scale, R, T0), projectAxis(scale, R, T1)};
}

// Gradient of sum_ik W_ik J_ik with respect to the view position; w0, w1 are the rows of W = dL / dJ.
__device__ __forceinline__ float3 lensJacobianGradient(const float3 p, const ViewIntrinsics& c, vec3 w0, vec3 w1)
{
	w0 *= c.focal_x;
	w1 *= c.focal_y;
	if (c.model == Lens::kFisheye)
	{
		float theta;
		const FisheyeTerms f = fisheyeTerms(p, c, theta);
		const float m = w0.y + w1.x, s = w0.x + w1.y, l = w0.z * p.x + w1.z * p.y;
		const float q = w0.x * p.x * p.x + m * p.x * p.y + w1.y * p.y * p.y;
		const float k = s * f.A + q * f.A2 + l * f.Az;
		return {k * p.x + f.A * (2.0f * w0.x * p.x + m * p.y) + w0.z * f.B,
			k * p.y + f.A * (2.0f * w1.y * p.y + m * p.x) + w1.z * f.B, s * f.B + q * f.Az + l * f.Bz};
	}
	const float R2 = p.x * p.x + p.y * p.y + p.z * p.z;
	const float h = poleDistance(p, sqrtf(R2)), ih = 1.0f / h, ih2 = ih * ih, iR2 = 1.0f / R2;
	const float n = 2.0f * ih2 * ih2 * (w0.x * p.z - w0.z * p.x);
	const float m = w1.x * p.x + w1.z * p.z, P = p.y * ih * iR2;
	const float t = m * p.y * ih * iR2 * (ih2 + 2.0f * iR2) + w1.y * iR2 * (ih - 2.0f * h * iR2);
	return {-n * p.x - w0.z * ih2 - P * w1.x + t * p.x,
		-m * ih * iR2 * (1.0f - 2.0f * p.y * p.y * iR2) - 2.0f * w1.y * h * p.y * iR2 * iR2,
		-n * p.z + w0.x * ih2 - P * w1.z + t * p.z};
}

// The pole a panorama Gaussian is projected around: +1 (below the camera), -1 (above it) or 0 for the equirectangular
// image itself. Near a pole one image row bends around a point and no ellipse fits; the equidistant plane around the
// pole (a fisheye looking along it, r = focal_y * angle) is regular there.
constexpr float kPolarSine = 0.70710678f;

__device__ __forceinline__ float panoramaPole(const float3 p, const ViewIntrinsics& c, const float range)
{
	return c.model == Lens::kEquirect && fabsf(p.y) > kPolarSine * range ? copysignf(1.0f, p.y) : 0.0f;
}

__device__ __forceinline__ ViewIntrinsics polarIntrinsics(const ViewIntrinsics& c)
{
	ViewIntrinsics q = c;
	q.model = Lens::kFisheye;
	q.focal_x = c.focal_y;
	q.cx = q.cy = q.k1 = q.k2 = q.k3 = q.k4 = 0.0f;
	q.max_angle = kPi;
	return q;
}

// Projection into the image, or into the polar plane (pixels from the pole along x and z) when pole != 0.
__device__ __forceinline__ bool projectSplat(const float3 p, const ViewIntrinsics& c, float2& pixel, LensJacobian& J,
	float& range, float& pole)
{
	pole = panoramaPole(p, c, sqrtf(p.x * p.x + p.y * p.y + p.z * p.z));
	if (pole == 0.0f)
		return projectLens(p, c, pixel, J, range);
	LensJacobian q;
	if (!projectLens({p.x, p.z, pole * p.y}, polarIntrinsics(c), pixel, q, range))
		return false;
	J = {{q.u.x, pole * q.u.z, q.u.y}, {q.v.x, pole * q.v.z, q.v.y}};
	return true;
}

__device__ __forceinline__ float3 splatJacobianGradient(const float3 p, const ViewIntrinsics& c, const float pole,
	const vec3 w0, const vec3 w1)
{
	if (pole == 0.0f)
		return lensJacobianGradient(p, c, w0, w1);
	const float3 g = lensJacobianGradient({p.x, p.z, pole * p.y}, polarIntrinsics(c),
		vec3(w0.x, w0.z, pole * w0.y), vec3(w1.x, w1.z, pole * w1.y));
	return {g.x, pole * g.z, g.y};
}

__device__ __forceinline__ float3 unprojectSplat(const float2 pixel, const float range, const ViewIntrinsics& c,
	const float pole)
{
	if (pole == 0.0f)
		return unprojectLens(pixel, range, c);
	const float3 q = unprojectLens(pixel, range, polarIntrinsics(c));
	return {q.x, pole * q.z, q.y};
}
