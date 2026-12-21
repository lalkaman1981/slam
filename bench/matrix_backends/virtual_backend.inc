// Included twice by backends.hpp, inside a namespace, with MAYBE_FINAL empty or `final`. No includes here.

struct VVec3;

struct IVec3 {
	virtual ~IVec3() = default;
	virtual VVec3 plus(const IVec3& o) const = 0;
	virtual VVec3 minus(const IVec3& o) const = 0;
	virtual double norm() const = 0;
};

struct IMat3 {
	virtual ~IMat3() = default;
	virtual VVec3 times(const IVec3& v) const = 0;
};

// the only IVec3 implementation, so operations downcast their argument to it
struct VVec3 MAYBE_FINAL : IVec3 {
	std::array<double, 3> v{};
	VVec3() = default;
	VVec3(double x, double y, double z) : v{x, y, z} {}
	double& operator[](int i) { return v[i]; }  // input conversion only, not an interface operation
	double operator[](int i) const { return v[i]; }

	// a + o
	VVec3 plus(const IVec3& o) const override {
		const auto& w = static_cast<const VVec3&>(o).v;
		return {v[0] + w[0], v[1] + w[1], v[2] + w[2]};
	}
	// a - o
	VVec3 minus(const IVec3& o) const override {
		const auto& w = static_cast<const VVec3&>(o).v;
		return {v[0] - w[0], v[1] - w[1], v[2] - w[2]};
	}
	// sqrt(v . v)
	double norm() const override { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
};

struct VMat3 MAYBE_FINAL : IMat3 {
	std::array<double, 9> m{};
	double& operator()(int r, int c) { return m[r * 3 + c]; }
	double operator()(int r, int c) const { return m[r * 3 + c]; }

	// (M x)_r = sum_c M_rc x_c
	VVec3 times(const IVec3& x) const override {
		const auto& w = static_cast<const VVec3&>(x).v;
		return {m[0] * w[0] + m[1] * w[1] + m[2] * w[2],
		        m[3] * w[0] + m[4] * w[1] + m[5] * w[2],
		        m[6] * w[0] + m[7] * w[1] + m[8] * w[2]};
	}
};

// operators see only the interface, so each is one virtual call
inline VVec3 operator+(const IVec3& a, const IVec3& b) { return a.plus(b); }
inline VVec3 operator-(const IVec3& a, const IVec3& b) { return a.minus(b); }
inline VVec3 operator*(const IMat3& M, const IVec3& x) { return M.times(x); }

struct Backend {
	using Vec3 = VVec3;
	using Mat3 = VMat3;
};
