#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr int kMaxRefDimension = 800;
constexpr int kMaxFrameDimension = 960;
constexpr int kOrbFeatures = 1800;

struct Features {
    std::vector<cv::KeyPoint> points;
    cv::Mat descriptors;
    cv::Size size;
    float physicalWidthMeters = 0.18f;
    float aspectRatio = 1.0f;
};

struct DetectionRecord {
    int32_t id = -1;
    int32_t inliers = 0;
    float aspectRatio = 1.0f;
    float cornersUV[8] = {};
    float tvec[3] = {};
    float rotMatrix[9] = {};
    int32_t hasPose = 0;
    float centerU = 0.0f;
    float centerV = 0.0f;
};

bool IsValidConvexQuad(const std::vector<cv::Point2f>& pts, int frameW, int frameH) {
    if (pts.size() != 4 || frameW <= 0 || frameH <= 0) {
        return false;
    }

    const float invW = 1.0f / static_cast<float>(frameW);
    const float invH = 1.0f / static_cast<float>(frameH);

    for (const auto& p : pts) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
            return false;
        }
        const float u = p.x * invW;
        const float v = p.y * invH;
        if (u < -0.75f || u > 1.75f || v < -0.75f || v > 1.75f) {
            return false;
        }
    }

    int sign = 0;
    double area2 = 0.0;
    for (int i = 0; i < 4; ++i) {
        const cv::Point2f& a = pts[i];
        const cv::Point2f& b = pts[(i + 1) & 3];
        const cv::Point2f& c = pts[(i + 2) & 3];

        const float abx = b.x - a.x;
        const float aby = b.y - a.y;
        const float bcx = c.x - b.x;
        const float bcy = c.y - b.y;
        const float cross = abx * bcy - aby * bcx;
        if (std::abs(cross) < 1e-3f) {
            return false;
        }
        const int curSign = cross > 0.0f ? 1 : -1;
        if (sign == 0) {
            sign = curSign;
        } else if (sign != curSign) {
            return false;
        }

        area2 += static_cast<double>(a.x) * b.y - static_cast<double>(b.x) * a.y;
    }

    const double quadArea = 0.5 * std::abs(area2);
    const double frameArea = static_cast<double>(frameW) * static_cast<double>(frameH);
    const double areaRatio = quadArea / std::max(1.0, frameArea);
    return areaRatio >= 0.002 && areaRatio <= 2.5;
}

bool ComputePoseIPPE(
    const std::vector<cv::Point2f>& imgCorners,
    float physicalWidthMeters,
    float aspectRatio,
    float fx,
    float fy,
    float cx,
    float cy,
    float outTvec[3],
    float outRot[9]) {
    if (fx <= 1.0f || fy <= 1.0f || imgCorners.size() != 4) {
        return false;
    }

    const float w = physicalWidthMeters > 0.01f ? physicalWidthMeters : 0.18f;
    const float h = w / std::max(0.2f, aspectRatio);
    const float hw = w * 0.5f;
    const float hh = h * 0.5f;

    // Object space: +X right, +Y up, +Z out of front toward viewer.
    // Order matches imgCorners: TL, TR, BR, BL.
    const std::vector<cv::Point3f> objPts = {
        {-hw, +hh, 0.0f},
        {+hw, +hh, 0.0f},
        {+hw, -hh, 0.0f},
        {-hw, -hh, 0.0f}
    };

    const cv::Mat K = (cv::Mat_<double>(3, 3) <<
        static_cast<double>(fx), 0.0, static_cast<double>(cx),
        0.0, static_cast<double>(fy), static_cast<double>(cy),
        0.0, 0.0, 1.0);
    const cv::Mat distCoeffs = cv::Mat::zeros(4, 1, CV_64F);

    cv::Mat rvec, tvec;
    if (!cv::solvePnP(objPts, imgCorners, K, distCoeffs, rvec, tvec, false, cv::SOLVEPNP_IPPE)) {
        return false;
    }

    if (tvec.rows != 3 || tvec.cols != 1 || rvec.rows != 3 || rvec.cols != 1) {
        return false;
    }

    const double tx = tvec.at<double>(0, 0);
    const double ty = tvec.at<double>(1, 0);
    const double tz = tvec.at<double>(2, 0);
    if (!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(tz)) {
        return false;
    }
    if (tz < 0.12 || tz > 3.5) {
        return false;
    }

    cv::Mat R;
    cv::Rodrigues(rvec, R);
    if (R.rows != 3 || R.cols != 3) {
        return false;
    }

    const double det = cv::determinant(R);
    if (!std::isfinite(det) || det <= 0.5) {
        return false;
    }

    // Object +Z points out of the photo front toward the camera (+Z_cv points away from camera),
    // so the transformed front normal R * (0, 0, 1) must have negative Z component in OpenCV camera space.
    if (R.at<double>(2, 2) >= -0.05) {
        return false;
    }

    outTvec[0] = static_cast<float>(tx);
    outTvec[1] = static_cast<float>(ty);
    outTvec[2] = static_cast<float>(tz);

    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            const double val = R.at<double>(row, col);
            if (!std::isfinite(val)) {
                return false;
            }
            outRot[row * 3 + col] = static_cast<float>(val);
        }
    }

    return true;
}

}  // namespace

extern "C" {

struct PhotoDetection {
    int32_t id;
    int32_t inliers;
    float aspectRatio;
    float cornersUV[8];
    float tvec[3];
    float rotMatrix[9];
    int32_t hasPose;
};

struct Matcher {
    cv::Ptr<cv::ORB> orb = cv::ORB::create(kOrbFeatures);
    cv::BFMatcher matcher{cv::NORM_HAMMING};
    std::map<int, Features> references;
    int lastBestUnique = 0;
    int lastBestInliers = 0;
    int lastBestStage = 0;

    Features extractGray(const uint8_t* grayTopDown, int width, int height, int maxDim, float* outScale) const {
        cv::Mat gray(height, width, CV_8UC1, const_cast<uint8_t*>(grayTopDown));
        cv::Mat working;
        float scale = 1.0f;
        const int longest = std::max(width, height);
        if (longest > maxDim && maxDim > 0) {
            scale = static_cast<float>(maxDim) / static_cast<float>(longest);
            const int dstW = std::max(64, static_cast<int>(std::lround(width * scale)));
            const int dstH = std::max(64, static_cast<int>(std::lround(height * scale)));
            scale = static_cast<float>(dstW) / static_cast<float>(width);
            cv::resize(gray, working, cv::Size(dstW, dstH), 0.0, 0.0, cv::INTER_AREA);
        } else {
            working = gray;
        }

        if (outScale != nullptr) {
            *outScale = scale;
        }

        Features features;
        features.size = working.size();
        orb->detectAndCompute(working, cv::noArray(), features.points, features.descriptors);
        return features;
    }

    bool matchSingleTarget(
        int id,
        const Features& reference,
        const Features& frame,
        float fx,
        float fy,
        float cx,
        float cy,
        int minInliers,
        float minInlierFraction,
        float ratio,
        float reprojectionPx,
        DetectionRecord& outRecord,
        int& bestRawInliers,
        int& bestUniqueOut,
        int& bestStageOut) const {
        auto recordDebug = [&](int uniq, int inl, int stage) {
            if (inl > bestRawInliers || (inl == bestRawInliers && stage > bestStageOut)) {
                bestRawInliers = inl;
                bestUniqueOut = uniq;
                bestStageOut = stage;
            }
        };

        if (reference.descriptors.empty() || frame.descriptors.empty()) {
            return false;
        }

        std::vector<std::vector<cv::DMatch>> neighbors;
        matcher.knnMatch(reference.descriptors, frame.descriptors, neighbors, 2);

        std::unordered_map<int, cv::DMatch> unique;
        unique.reserve(neighbors.size());
        for (const auto& pair : neighbors) {
            if (pair.size() != 2 || pair[0].distance >= ratio * pair[1].distance) {
                continue;
            }
            const auto& match = pair[0];
            auto found = unique.find(match.trainIdx);
            if (found == unique.end() || match.distance < found->second.distance) {
                unique[match.trainIdx] = match;
            }
        }

        const int uniqueCount = static_cast<int>(unique.size());
        if (uniqueCount < 4) {
            recordDebug(uniqueCount, 0, 0);
            return false;
        }

        std::vector<cv::Point2f> source;
        std::vector<cv::Point2f> target;
        source.reserve(unique.size());
        target.reserve(unique.size());
        for (const auto& item : unique) {
            source.push_back(reference.points[item.second.queryIdx].pt);
            target.push_back(frame.points[item.second.trainIdx].pt);
        }

        cv::Mat mask;
        cv::Mat H = cv::findHomography(source, target, cv::RANSAC, reprojectionPx, mask);
        if (H.empty() || mask.empty()) {
            recordDebug(uniqueCount, 0, 0);
            return false;
        }

        const int inliers = cv::countNonZero(mask);
        if (inliers < minInliers) {
            recordDebug(uniqueCount, inliers, 0);
            return false;
        }

        if (minInlierFraction > 0.0f && static_cast<float>(inliers) < minInlierFraction * static_cast<float>(uniqueCount)) {
            recordDebug(uniqueCount, inliers, 1);
            return false;
        }

        std::vector<cv::Point2f> consistent;
        consistent.reserve(static_cast<size_t>(inliers));
        for (size_t i = 0; i < source.size(); ++i) {
            if (mask.at<unsigned char>(static_cast<int>(i)) != 0) {
                consistent.push_back(source[i]);
            }
        }

        if (consistent.size() < 4) {
            recordDebug(uniqueCount, inliers, 2);
            return false;
        }

        std::vector<cv::Point2f> coverage;
        cv::convexHull(consistent, coverage);
        if (cv::contourArea(coverage) < 0.010 * static_cast<double>(reference.size.area())) {
            recordDebug(uniqueCount, inliers, 2);
            return false;
        }

        const float rw = static_cast<float>(reference.size.width);
        const float rh = static_cast<float>(reference.size.height);
        const std::vector<cv::Point2f> refCorners = {
            {0.0f, 0.0f},
            {rw, 0.0f},
            {rw, rh},
            {0.0f, rh}
        };

        std::vector<cv::Point2f> imgCorners;
        cv::perspectiveTransform(refCorners, imgCorners, H);
        if (!IsValidConvexQuad(imgCorners, frame.size.width, frame.size.height)) {
            recordDebug(uniqueCount, inliers, 3);
            return false;
        }

        recordDebug(uniqueCount, inliers, 4);

        outRecord = {};
        outRecord.id = id;
        outRecord.inliers = inliers;
        outRecord.aspectRatio = reference.aspectRatio;

        const float invFW = 1.0f / static_cast<float>(frame.size.width);
        const float invFH = 1.0f / static_cast<float>(frame.size.height);
        float sumU = 0.0f;
        float sumV = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const float u = imgCorners[i].x * invFW;
            const float v = imgCorners[i].y * invFH;
            outRecord.cornersUV[i * 2] = u;
            outRecord.cornersUV[i * 2 + 1] = v;
            sumU += u;
            sumV += v;
        }
        outRecord.centerU = sumU * 0.25f;
        outRecord.centerV = sumV * 0.25f;

        if (ComputePoseIPPE(
                imgCorners,
                reference.physicalWidthMeters,
                reference.aspectRatio,
                fx,
                fy,
                cx,
                cy,
                outRecord.tvec,
                outRecord.rotMatrix)) {
            outRecord.hasPose = 1;
        } else {
            outRecord.hasPose = 0;
        }

        return true;
    }
};

EXPORT Matcher* photo_create() noexcept {
    try {
        return new Matcher();
    } catch (...) {
        return nullptr;
    }
}

EXPORT void photo_destroy(Matcher* matcher) noexcept {
    delete matcher;
}

EXPORT void photo_clear(Matcher* matcher) noexcept {
    if (matcher != nullptr) {
        matcher->references.clear();
    }
}

EXPORT int photo_add_gray(
    Matcher* matcher,
    int id,
    const uint8_t* grayTopDown,
    int width,
    int height,
    float physicalWidthMeters) noexcept {
    try {
        if (matcher == nullptr || grayTopDown == nullptr || width < 32 || height < 32) {
            return -1;
        }
        float dummyScale = 1.0f;
        Features features = matcher->extractGray(grayTopDown, width, height, kMaxRefDimension, &dummyScale);
        if (features.descriptors.rows < 4) {
            return 0;
        }
        features.physicalWidthMeters = physicalWidthMeters > 0.01f ? physicalWidthMeters : 0.18f;
        features.aspectRatio = static_cast<float>(width) / static_cast<float>(height);
        matcher->references[id] = std::move(features);
        return 1;
    } catch (...) {
        return -1;
    }
}

EXPORT int photo_match_multi_gray(
    Matcher* matcher,
    const uint8_t* grayTopDown,
    int width,
    int height,
    float fx,
    float fy,
    float cx,
    float cy,
    int minInliers,
    float minInlierFraction,
    float ratio,
    float reprojectionPx,
    PhotoDetection* outDetections,
    int maxDetections,
    int* outBestRawInliers) noexcept {
    try {
        if (outBestRawInliers != nullptr) {
            *outBestRawInliers = 0;
        }
        if (matcher != nullptr) {
            matcher->lastBestUnique = 0;
            matcher->lastBestInliers = 0;
            matcher->lastBestStage = 0;
        }

        if (matcher == nullptr || grayTopDown == nullptr || width < 32 || height < 32 ||
            outDetections == nullptr || maxDetections <= 0) {
            return -1;
        }
        if (matcher->references.empty()) {
            return 0;
        }

        float scale = 1.0f;
        const Features frame = matcher->extractGray(grayTopDown, width, height, kMaxFrameDimension, &scale);
        if (frame.descriptors.rows < 4) {
            return 0;
        }

        const float scaledFx = fx * scale;
        const float scaledFy = fy * scale;
        const float scaledCx = cx * scale;
        const float scaledCy = cy * scale;

        int bestRaw = 0;
        int bestUnique = 0;
        int bestStage = 0;
        std::vector<DetectionRecord> detections;
        detections.reserve(matcher->references.size());

        for (const auto& kv : matcher->references) {
            DetectionRecord rec;
            if (matcher->matchSingleTarget(
                    kv.first,
                    kv.second,
                    frame,
                    scaledFx,
                    scaledFy,
                    scaledCx,
                    scaledCy,
                    minInliers,
                    minInlierFraction,
                    ratio,
                    reprojectionPx,
                    rec,
                    bestRaw,
                    bestUnique,
                    bestStage)) {
                detections.push_back(rec);
            }
        }

        matcher->lastBestUnique = bestUnique;
        matcher->lastBestInliers = bestRaw;
        matcher->lastBestStage = bestStage;

        if (outBestRawInliers != nullptr) {
            *outBestRawInliers = bestRaw;
        }

        std::sort(detections.begin(), detections.end(), [](const DetectionRecord& a, const DetectionRecord& b) {
            return a.inliers > b.inliers;
        });

        // Suppress overlapping duplicate detections at the same image region.
        std::vector<DetectionRecord> filtered;
        filtered.reserve(detections.size());
        for (const auto& candidate : detections) {
            bool overlaps = false;
            for (const auto& kept : filtered) {
                const float du = candidate.centerU - kept.centerU;
                const float dv = candidate.centerV - kept.centerV;
                if (du * du + dv * dv < 0.08f * 0.08f) {
                    overlaps = true;
                    break;
                }
            }
            if (!overlaps) {
                filtered.push_back(candidate);
            }
        }

        const int count = std::min(maxDetections, static_cast<int>(filtered.size()));
        for (int i = 0; i < count; ++i) {
            const DetectionRecord& src = filtered[i];
            PhotoDetection& dst = outDetections[i];
            dst.id = src.id;
            dst.inliers = src.inliers;
            dst.aspectRatio = src.aspectRatio;
            std::memcpy(dst.cornersUV, src.cornersUV, sizeof(dst.cornersUV));
            std::memcpy(dst.tvec, src.tvec, sizeof(dst.tvec));
            std::memcpy(dst.rotMatrix, src.rotMatrix, sizeof(dst.rotMatrix));
            dst.hasPose = src.hasPose;
        }

        return count;
    } catch (...) {
        return -2;
    }
}

EXPORT void photo_get_last_debug(
    Matcher* matcher,
    int* outUnique,
    int* outInliers,
    int* outStage) noexcept {
    if (matcher == nullptr) {
        if (outUnique) *outUnique = 0;
        if (outInliers) *outInliers = 0;
        if (outStage) *outStage = 0;
        return;
    }
    if (outUnique) *outUnique = matcher->lastBestUnique;
    if (outInliers) *outInliers = matcher->lastBestInliers;
    if (outStage) *outStage = matcher->lastBestStage;
}

}  // extern "C"
