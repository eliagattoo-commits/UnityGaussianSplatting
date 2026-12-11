using System;
using System.Runtime.InteropServices;

/// <summary>
/// Thread-safe P/Invoke wrapper around the native OpenCV 4.12.0 plugin (libPhotoOpenCV.so)
/// providing multi-target ORB + RANSAC homography + 6-DoF solvePnP(IPPE) pose estimation.
/// </summary>
public sealed class NativePhotoOpenCV : IDisposable
{
    private const string LibraryName = "PhotoOpenCV";

    [StructLayout(LayoutKind.Sequential)]
    public struct NativePhotoDetection
    {
        public int id;
        public int inliers;
        public float aspectRatio;
        public float u0, v0;
        public float u1, v1;
        public float u2, v2;
        public float u3, v3;
        public float tx, ty, tz;
        public float r00, r01, r02;
        public float r10, r11, r12;
        public float r20, r21, r22;
        public int hasPose;
    }

    private IntPtr handle;

    public bool IsAvailable => handle != IntPtr.Zero;
    public int ReferenceCount { get; private set; }
    public string UnavailableReason { get; private set; }

    public NativePhotoOpenCV()
    {
        try
        {
            handle = photo_create();
            if (handle == IntPtr.Zero)
                UnavailableReason = "photo_create returned null";
        }
        catch (DllNotFoundException e)
        {
            handle = IntPtr.Zero;
            UnavailableReason = $"Native plugin missing: {e.Message}";
        }
        catch (EntryPointNotFoundException e)
        {
            handle = IntPtr.Zero;
            UnavailableReason = $"Native plugin entry point missing: {e.Message}";
        }
        catch (Exception e)
        {
            handle = IntPtr.Zero;
            UnavailableReason = $"Native plugin init failed: {e.Message}";
        }
    }

    public void Clear()
    {
        if (handle == IntPtr.Zero)
            return;

        photo_clear(handle);
        ReferenceCount = 0;
    }

    public bool AddReferenceGray(int id, byte[] grayTopDown, int width, int height, float physicalWidthMeters)
    {
        if (handle == IntPtr.Zero || grayTopDown == null || width < 32 || height < 32 || grayTopDown.Length < width * height)
            return false;

        int res = photo_add_gray(handle, id, grayTopDown, width, height, physicalWidthMeters);
        if (res > 0)
        {
            ReferenceCount++;
            return true;
        }
        return false;
    }

    public int MatchMultiGray(
        byte[] grayTopDown,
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
        NativePhotoDetection[] outDetections,
        out int bestRawInliers)
    {
        bestRawInliers = 0;
        if (handle == IntPtr.Zero || grayTopDown == null || outDetections == null || outDetections.Length == 0)
            return -1;

        if (width < 32 || height < 32 || grayTopDown.Length < width * height)
            return 0;

        int count = photo_match_multi_gray(
            handle,
            grayTopDown,
            width,
            height,
            fx,
            fy,
            cx,
            cy,
            minInliers,
            minInlierFraction,
            ratio,
            reprojectionPx,
            outDetections,
            outDetections.Length,
            out bestRawInliers);

        return count;
    }

    public void GetLastDebug(out int uniqueMatches, out int inliers, out int stage)
    {
        if (handle == IntPtr.Zero)
        {
            uniqueMatches = 0;
            inliers = 0;
            stage = 0;
            return;
        }
        photo_get_last_debug(handle, out uniqueMatches, out inliers, out stage);
    }

    public void Dispose()
    {
        if (handle == IntPtr.Zero)
            return;

        try
        {
            photo_destroy(handle);
        }
        catch
        {
            // Ignore errors during teardown.
        }
        handle = IntPtr.Zero;
        ReferenceCount = 0;
    }

    [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr photo_create();

    [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
    private static extern void photo_destroy(IntPtr matcher);

    [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
    private static extern void photo_clear(IntPtr matcher);

    [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
    private static extern int photo_add_gray(
        IntPtr matcher,
        int id,
        byte[] grayTopDown,
        int width,
        int height,
        float physicalWidthMeters);

    [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
    private static extern int photo_match_multi_gray(
        IntPtr matcher,
        byte[] grayTopDown,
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
        [In, Out] NativePhotoDetection[] outDetections,
        int maxDetections,
        out int outBestRawInliers);

    [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
    private static extern void photo_get_last_debug(
        IntPtr matcher,
        out int outUnique,
        out int outInliers,
        out int outStage);
}
