#pragma once

// Projection of a view. fx, fy, cx, cy are divided by the image width and height, so every downscaled level shares them;
// the pixel position is fx * W * x' + cx * W - 0.5. A pinhole view keeps using tan(fov / 2) and the image centre.
struct Lens
{
	enum Model { kPinhole = 0, kFisheye = 1, kEquirect = 2 };
	static constexpr int kFloats = 10;
	int model = kPinhole;
	float fx = 0.0f, fy = 0.0f, cx = 0.5f, cy = 0.5f;
	float k1 = 0.0f, k2 = 0.0f, k3 = 0.0f, k4 = 0.0f;
	float max_angle = 0.0f;  // incidence angle beyond which Gaussians are dropped (fisheye)
};
