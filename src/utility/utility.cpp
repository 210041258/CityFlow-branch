#include "utility/utility.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <numeric>

#include "rapidjson/filereadstream.h"
#include "rapidjson/filewritestream.h"
#include "rapidjson/cursorstreamwrapper.h"
#include "rapidjson/writer.h"
#include "rapidjson/document.h"
#include "rapidjson/error/en.h"

namespace CityFlow {

namespace {

constexpr double kParallelEps = 1e-12;
constexpr double kPi          = 3.14159265358979323846;

class FileHandle {
public:
    explicit FileHandle(FILE *f = nullptr) noexcept : f_(f) {}

    ~FileHandle() { reset(); }

    FileHandle(const FileHandle &) = delete;
    FileHandle &operator=(const FileHandle &) = delete;

    FileHandle(FileHandle &&other) noexcept : f_(other.f_) {
        other.f_ = nullptr;
    }
    FileHandle &operator=(FileHandle &&other) noexcept {
        if (this != &other) {
            reset();
            f_ = other.f_;
            other.f_ = nullptr;
        }
        return *this;
    }

    void reset() noexcept {
        if (f_ != nullptr) {
            std::fclose(f_);
            f_ = nullptr;
        }
    }

    FILE *get() const noexcept { return f_; }

    FILE *release() noexcept {
        FILE *tmp = f_;
        f_ = nullptr;
        return tmp;
    }

    explicit operator bool() const noexcept { return f_ != nullptr; }

private:
    FILE *f_ = nullptr;
};

}  // namespace

Point operator*(const Point &A, double k) { return {A.x * k, A.y * k}; }
Point operator-(const Point &A, const Point &B) { return {A.x - B.x, A.y - B.y}; }
Point operator+(const Point &A, const Point &B) { return {A.x + B.x, A.y + B.y}; }
Point operator-(const Point &A) { return {-A.x, -A.y}; }

Point calcIntersectPoint(Point A, Point B, Point C, Point D) {
    const Vector u = B - A;
    const Vector v = D - C;
    const double denom = crossMultiply(u, v);

    if (std::fabs(denom) < kParallelEps) {
        return A;
    }

    const double t = crossMultiply(C - A, v) / denom;
    return A + u * t;
}

double crossMultiply(const Point &A, const Point &B) {
    return A.x * B.y - A.y * B.x;
}

double dotMultiply(const Point &A, const Point &B) {
    return A.x * B.x + A.y * B.y;
}

double calcAng(Point A, Point B) {
    double diff = std::fabs(A.ang() - B.ang());
    if (diff > kPi) diff = 2.0 * kPi - diff;
    if (diff > kPi / 2.0) diff = kPi - diff;
    return diff;
}

bool onSegment(Point A, Point B, Point P) {
    const double v1 = crossMultiply(B - A, P - A);
    const double v2 = dotMultiply(P - A, P - B);
    return Point::sign(v1) == 0 && Point::sign(v2) <= 0;
}

double Point::len() {
    return std::hypot(x, y);
}

Point Point::unit() {
    const double l = std::hypot(x, y);
    if (l < kParallelEps) return {0.0, 0.0};
    return {x / l, y / l};
}

Point Point::normal() {
    return {-y, x};
}

Point::Point(double x, double y) : x(x), y(y) {}

double Point::ang() {
    return std::atan2(y, x);
}

int Point::sign(double x) {
    return (x + Point::eps > 0) - (x < Point::eps);
}

std::vector<int> generateRandomIndices(size_t n, std::mt19937 *rnd) {
    std::vector<int> indices(n);
    std::iota(indices.begin(), indices.end(), 0);
    if (rnd != nullptr) {
        std::shuffle(indices.begin(), indices.end(), *rnd);
    }
    return indices;
}

bool readJsonFromFile(const std::string &filename, rapidjson::Document &document) {
    FileHandle file(std::fopen(filename.c_str(), "r"));
    if (!file) return false;

    char readBuffer[JSON_BUFFER_SIZE];
    rapidjson::FileReadStream is(file.get(), readBuffer, sizeof(readBuffer));
    rapidjson::CursorStreamWrapper<rapidjson::FileReadStream> csw(is);

    document.ParseStream(csw);

    if (document.HasParseError()) {
        std::cerr << "Json parsing error at line " << csw.GetLine() << '\n'
                  << rapidjson::GetParseError_En(document.GetParseError())
                  << std::endl;
        document.SetNull();
        throw JsonFormatError("Json parsing error");
    }
    return true;
}

bool writeJsonToFile(const std::string &filename, const rapidjson::Document &document) {
    FileHandle file(std::fopen(filename.c_str(), "w"));
    if (!file) return false;

    char writeBuffer[JSON_BUFFER_SIZE];
    rapidjson::FileWriteStream os(file.get(), writeBuffer, sizeof(writeBuffer));
    rapidjson::Writer<rapidjson::FileWriteStream> writer(os);

    const bool ok = document.Accept(writer);
    writer.Flush();
    return ok;
}

const rapidjson::Value &getJsonMemberValue(const std::string &name,
                                           const rapidjson::Value &object) {
    assert(object.IsObject());
    auto iter = object.FindMember(name.c_str());
    if (iter == object.MemberEnd()) {
        throw JsonMemberMiss(name);
    }
    return iter->value;
}

const rapidjson::Value &getJsonMemberObject(const std::string &name,
                                            const rapidjson::Value &object) {
    const auto &value = getJsonMemberValue(name, object);
    if (!value.IsObject()) {
        throw JsonTypeError(name, "object");
    }
    return value;
}

const rapidjson::Value &getJsonMemberArray(const std::string &name,
                                           const rapidjson::Value &object) {
    const auto &value = getJsonMemberValue(name, object);
    if (!value.IsArray()) {
        throw JsonTypeError(name, "array");
    }
    return value;
}

template <>
bool jsonConvertableTo<double>(const rapidjson::Value &valu/*We do not differentiate 123.0 and 123e*/) {
    
    return value.IsNumber();
}

}  // namespace CityFlow
