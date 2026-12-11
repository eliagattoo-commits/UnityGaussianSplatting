using System;
using UnityEngine;

/// <summary>
/// Wraps the Android Camera2 bridge (com.glimpse.camera.QuestCamera2Bridge) on Quest 3
/// to supply top-down Y-plane grayscale frames, scaled camera intrinsics, and camera-to-head
/// extrinsics. Falls back gracefully in the Unity Editor.
/// </summary>
public sealed class QuestCamera2Source : IDisposable
{
    public string Status { get; private set; } = "Idle";
    public bool IsRunning { get; private set; }
    public bool HasIntrinsics { get; private set; }
    public bool HasExtrinsics { get; private set; }
    public int FrameWidth { get; private set; }
    public int FrameHeight { get; private set; }
    public long FrameSequence { get; private set; }

#if UNITY_ANDROID && !UNITY_EDITOR
    private AndroidJavaObject bridge;
    private AndroidJavaObject unityActivity;
    private long lastSequence;
    private float fx, fy, cx, cy;
    private Vector3 localPosUnity;
    private Quaternion localRotUnity = Quaternion.identity;
    private float nextMetaPollTime;
    private float nextStatusPollTime;
    private byte[] reusableFrameBuffer;

    public void StartCamera(int requestedWidth, int requestedHeight)
    {
        try
        {
            EnsureBridge();
            if (bridge == null || unityActivity == null)
            {
                Status = "Camera2 bridge unavailable";
                return;
            }

            bridge.Call("startCamera", unityActivity, requestedWidth, requestedHeight);
            RefreshState(force: true);
        }
        catch (Exception e)
        {
            IsRunning = false;
            Status = $"JNI start err: {e.Message}";
        }
    }

    public void Pause()
    {
        if (bridge == null)
            return;

        try
        {
            bridge.Call("pauseCamera");
            RefreshState(force: true);
        }
        catch (Exception e)
        {
            IsRunning = false;
            Status = $"JNI pause err: {e.Message}";
        }
    }

    public void Resume(int requestedWidth, int requestedHeight)
    {
        StartCamera(requestedWidth, requestedHeight);
    }

    public void Stop()
    {
        if (bridge == null)
            return;

        try
        {
            bridge.Call("stopCamera");
            RefreshState(force: true);
        }
        catch (Exception e)
        {
            IsRunning = false;
            Status = $"JNI stop err: {e.Message}";
        }
    }

    public void PollStatusIfDue()
    {
        RefreshState(force: false);
    }

    public bool TryAcquireLatestFrame(out byte[] grayTopDown, out int width, out int height, out long seq)
    {
        grayTopDown = null;
        width = 0;
        height = 0;
        seq = 0;

        if (bridge == null)
            return false;

        try
        {
            RefreshState(force: true);
            if (!IsRunning)
                return false;

            long currentSeq = FrameSequence;
            if (currentSeq <= 0 || currentSeq == lastSequence)
                return false;

            sbyte[] signedFrame = bridge.Call<sbyte[]>("copyLatestGrayscaleFrame");
            int expectedBytes = FrameWidth * FrameHeight;
            if (signedFrame == null || FrameWidth < 32 || FrameHeight < 32 || signedFrame.Length < expectedBytes)
                return false;

            if (reusableFrameBuffer == null || reusableFrameBuffer.Length != expectedBytes)
                reusableFrameBuffer = new byte[expectedBytes];

            Buffer.BlockCopy(signedFrame, 0, reusableFrameBuffer, 0, expectedBytes);
            lastSequence = currentSeq;
            grayTopDown = reusableFrameBuffer;
            width = FrameWidth;
            height = FrameHeight;
            seq = currentSeq;
            return true;
        }
        catch (Exception e)
        {
            Status = $"JNI frame err: {e.Message}";
            return false;
        }
    }

    public bool TryGetIntrinsics(out float outFx, out float outFy, out float outCx, out float outCy)
    {
        outFx = fx;
        outFy = fy;
        outCx = cx;
        outCy = cy;
        return HasIntrinsics;
    }

    public bool TryGetExtrinsics(out Vector3 outLocalPosUnity, out Quaternion outLocalRotUnity)
    {
        outLocalPosUnity = localPosUnity;
        outLocalRotUnity = localRotUnity;
        return HasExtrinsics;
    }

    public void Dispose()
    {
        if (bridge != null)
        {
            try
            {
                bridge.Call("stopCamera");
            }
            catch
            {
                // Ignore cleanup exceptions.
            }
            bridge.Dispose();
            bridge = null;
        }
        if (unityActivity != null)
        {
            unityActivity.Dispose();
            unityActivity = null;
        }
    }

    private void EnsureBridge()
    {
        if (unityActivity == null)
        {
            using AndroidJavaClass unityPlayer = new AndroidJavaClass("com.unity3d.player.UnityPlayer");
            unityActivity = unityPlayer.GetStatic<AndroidJavaObject>("currentActivity");
        }
        if (bridge == null)
        {
            bridge = new AndroidJavaObject("com.glimpse.camera.QuestCamera2Bridge");
        }
    }

    private void RefreshState(bool force)
    {
        if (bridge == null)
            return;

        if (!force && Time.unscaledTime < nextStatusPollTime)
            return;

        nextStatusPollTime = Time.unscaledTime + 0.25f;

        IsRunning = bridge.Call<bool>("isRunning");
        Status = bridge.Call<string>("getStatus") ?? "Unknown";
        FrameWidth = bridge.Call<int>("getFrameWidth");
        FrameHeight = bridge.Call<int>("getFrameHeight");
        FrameSequence = bridge.Call<long>("getFrameSequence");

        if (Time.unscaledTime >= nextMetaPollTime || (!HasIntrinsics && IsRunning))
        {
            nextMetaPollTime = Time.unscaledTime + 1.0f;

            float[] intr = bridge.Call<float[]>("getIntrinsics");
            if (intr != null && intr.Length >= 4 && intr[0] > 1f && intr[1] > 1f)
            {
                fx = intr[0];
                fy = intr[1];
                cx = intr[2];
                cy = intr[3];
                HasIntrinsics = true;
            }

            float[] extr = bridge.Call<float[]>("getExtrinsics");
            if (extr != null && extr.Length >= 8 && extr[7] > 0.5f)
            {
                // Convert Quest Android right-handed camera pose (+Z backward / flipped Z) to Unity left-handed space.
                localPosUnity = new Vector3(extr[0], extr[1], -extr[2]);
                localRotUnity = new Quaternion(-extr[3], -extr[4], extr[5], extr[6]);
                if (localRotUnity.x == 0f && localRotUnity.y == 0f && localRotUnity.z == 0f && localRotUnity.w == 0f)
                    localRotUnity = Quaternion.identity;
                else
                    localRotUnity.Normalize();
                HasExtrinsics = true;
            }
        }
    }
#else
    private WebCamTexture editorWebCam;
    private Color32[] editorPixels;
    private byte[] editorGrayBuffer;
    private bool editorPaused;

    public void StartCamera(int requestedWidth, int requestedHeight)
    {
        editorPaused = false;
        if (editorWebCam != null)
        {
            if (!editorWebCam.isPlaying)
                editorWebCam.Play();
            IsRunning = editorWebCam.isPlaying;
            Status = IsRunning ? $"Editor WebCam {editorWebCam.width}x{editorWebCam.height}" : "Editor WebCam paused";
            return;
        }

        WebCamDevice[] devices = WebCamTexture.devices;
        if (devices == null || devices.Length == 0)
        {
            IsRunning = false;
            Status = "Editor mode (no Quest camera)";
            return;
        }

        editorWebCam = new WebCamTexture(devices[0].name, requestedWidth, requestedHeight, 30);
        editorWebCam.Play();
        IsRunning = true;
        Status = $"Editor WebCam ({devices[0].name})";
    }

    public void Pause()
    {
        editorPaused = true;
        if (editorWebCam != null && editorWebCam.isPlaying)
            editorWebCam.Pause();
        IsRunning = false;
        Status = "Paused";
    }

    public void Resume(int requestedWidth, int requestedHeight)
    {
        editorPaused = false;
        if (editorWebCam == null)
        {
            StartCamera(requestedWidth, requestedHeight);
            return;
        }
        editorWebCam.Play();
        IsRunning = true;
        Status = $"Editor WebCam {editorWebCam.width}x{editorWebCam.height}";
    }

    public void Stop()
    {
        editorPaused = true;
        if (editorWebCam != null)
        {
            if (editorWebCam.isPlaying)
                editorWebCam.Stop();
            UnityEngine.Object.Destroy(editorWebCam);
            editorWebCam = null;
        }
        IsRunning = false;
        Status = "Stopped";
    }

    public void PollStatusIfDue()
    {
    }

    public bool TryAcquireLatestFrame(out byte[] grayTopDown, out int width, out int height, out long seq)
    {
        grayTopDown = null;
        width = 0;
        height = 0;
        seq = 0;

        if (editorPaused || editorWebCam == null || !editorWebCam.isPlaying)
            return false;

        if (!editorWebCam.didUpdateThisFrame || editorWebCam.width < 64 || editorWebCam.height < 64)
            return false;

        int w = editorWebCam.width;
        int h = editorWebCam.height;
        FrameWidth = w;
        FrameHeight = h;

        int count = w * h;
        if (editorPixels == null || editorPixels.Length != count)
            editorPixels = new Color32[count];
        if (editorGrayBuffer == null || editorGrayBuffer.Length != count)
            editorGrayBuffer = new byte[count];

        editorWebCam.GetPixels32(editorPixels);
        bool flipY = !editorWebCam.videoVerticallyMirrored;

        for (int y = 0; y < h; y++)
        {
            int sy = flipY ? (h - 1 - y) : y;
            int srcRow = sy * w;
            int dstRow = y * w;
            for (int x = 0; x < w; x++)
            {
                Color32 c = editorPixels[srcRow + x];
                editorGrayBuffer[dstRow + x] = (byte)((c.r * 77 + c.g * 150 + c.b * 29) >> 8);
            }
        }

        grayTopDown = editorGrayBuffer;
        width = w;
        height = h;
        seq = Time.frameCount;
        return true;
    }

    public bool TryGetIntrinsics(out float outFx, out float outFy, out float outCx, out float outCy)
    {
        outFx = 0f;
        outFy = 0f;
        outCx = 0f;
        outCy = 0f;
        return false;
    }

    public bool TryGetExtrinsics(out Vector3 outLocalPosUnity, out Quaternion outLocalRotUnity)
    {
        outLocalPosUnity = Vector3.zero;
        outLocalRotUnity = Quaternion.identity;
        return false;
    }

    public void Dispose()
    {
        Stop();
    }
#endif
}
