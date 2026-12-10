using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using TMPro;
using Unity.XR.CoreUtils;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.UI;
using UnityEngine.XR;
using UnityEngine.XR.Hands;
#if UNITY_ANDROID
using UnityEngine.Android;
#endif

/// <summary>
/// Standalone Meta Quest 3 photobook recognizer:
/// captures headset camera frames via WebCamTexture, runs pure-C# FAST+rBRIEF+RANSAC
/// matching against reference images in StreamingAssets, highlights recognized printed
/// photos with a minimal white glowing frame + ring cursor, and opens the corresponding
/// .ply memory above the photobook via right-hand ray+pinch or direct index-finger tap.
/// </summary>
[DisallowMultipleComponent]
public class PhotobookPhotoRecognizer : MonoBehaviour
{
    [Header("References")]
    [SerializeField] private MemoryLibraryController libraryController;
    [SerializeField] private Transform xrOrigin;
    [SerializeField] private Camera headCamera;

    [Header("Camera & Matching")]
    [SerializeField] private int requestedCameraWidth = 1280;
    [SerializeField] private int requestedCameraHeight = 960;
    [SerializeField] private int matcherFrameWidth = 480;
    [SerializeField] private int referenceMaxDimension = 420;
    [SerializeField] private float recognitionIntervalSeconds = 0.22f;
    [SerializeField] private float cameraHorizontalFovDeg = 88f;
    [SerializeField] private float trackingTimeoutSeconds = 2.6f;

    [Header("3D Placement")]
    [SerializeField] private float minTableDepthMeters = 0.28f;
    [SerializeField] private float maxTableDepthMeters = 1.65f;
    [SerializeField] private float poseSmoothSpeed = 12f;
    [SerializeField] private float splatElevationMeters = 0.28f;
    [SerializeField] private float splatForwardOffsetMeters = 0.08f;

    [Header("Selection & Feedback")]
    [SerializeField] private float maxRayDistance = 2.5f;
    [SerializeField] private float tapTriggerDistanceMeters = 0.032f;
    [SerializeField] private float tapReleaseDistanceMeters = 0.05f;
    [SerializeField] private float tapPlanarMarginMeters = 0.015f;
    [SerializeField] private float selectionCooldownSeconds = 0.55f;
    [SerializeField, Range(0f, 1f)] private float hoverHapticAmplitude = 0.2f;
    [SerializeField] private float hoverHapticDuration = 0.015f;
    [SerializeField, Range(0f, 1f)] private float selectHapticAmplitude = 0.6f;
    [SerializeField] private float selectHapticDuration = 0.045f;

    private class TrackedPhotoSlot
    {
        public int memoryIndex;
        public string displayName;
        public float physicalWidthMeters;
        public float aspectRatio;
        public float lastSeenTime;
        public bool visible;
        public bool hoveredByRay;
        public bool fingerArmedLeft = true;
        public bool fingerArmedRight = true;
        public Vector3 targetPos;
        public Quaternion targetRot;
        public Vector3 currentPos;
        public Quaternion currentRot;
        public bool hasInitializedPose;

        public GameObject root;
        public Canvas canvas;
        public RectTransform canvasRect;
        public Image borderImage;
        public Image pillBackground;
        public TextMeshProUGUI labelText;
    }

    private readonly PhotobookFeatureMatcher matcher = new PhotobookFeatureMatcher();
    private readonly Dictionary<int, TrackedPhotoSlot> slotsByMemoryIndex = new();
    private readonly List<XRHandSubsystem> handSubsystems = new();
    private readonly List<UnityEngine.XR.InputDevice> inputDevices = new();

    private WebCamTexture webCam;
    private Color32[] rawCamPixels;
    private byte[] grayMatchBuffer;
    private int matchBufferW;
    private int matchBufferH;

    private Task<List<PhotobookFeatureMatcher.DetectionResult>> activeMatchTask;
    private Vector3 snapshotCamPos;
    private Quaternion snapshotCamRot;
    private float lastMatchDispatchTime;
    private float lastSelectionTime = -10f;
    private bool permissionsReady;
    private bool cameraStarted;
    private bool referencesLoaded;
    private bool prevRightPinch;
    private int hoveredMemoryIndex = -1;

    private XRHandSubsystem handSubsystem;
    private float nextSubsystemPollTime;

    private Sprite roundedBorderSprite;
    private Sprite pillBgSprite;
    private Sprite cursorRingSprite;
    private AudioSource spatialAudioSource;
    private AudioClip hoverTickClip;
    private AudioClip selectClickClip;
    private GameObject rayCursorObj;
    private Image rayCursorImage;
    private Canvas rayCursorCanvas;

    /// <summary>
    /// True while the user's right-hand ray hovers a recognized photo or a fingertip
    /// is inside close interaction proximity of a recognized photo.
    /// </summary>
    public bool IsInteractingWithPhoto { get; private set; }

    private void Awake()
    {
        ResolveReferences();
        CreateOverlayAssets();
        CreateSpatialAudio();
        CreateRayCursor();
    }

    private void OnEnable()
    {
        if (libraryController != null)
            libraryController.OnLibraryUpdated += HandleLibraryUpdated;
    }

    private void OnDisable()
    {
        if (libraryController != null)
            libraryController.OnLibraryUpdated -= HandleLibraryUpdated;
    }

    private void Start()
    {
        StartCoroutine(InitializePipelineCoroutine());
    }

    private void Update()
    {
        ResolveReferences();
        RefreshHandSubsystem();

        ConsumeCompletedMatchTask();
        DispatchMatchTaskIfReady();
        UpdateSlotTransformsAndVisibility();
        UpdatePhotoSelection();
    }

    private void OnDestroy()
    {
        if (webCam != null)
        {
            if (webCam.isPlaying)
                webCam.Stop();
            Destroy(webCam);
            webCam = null;
        }

        if (roundedBorderSprite != null) Destroy(roundedBorderSprite.texture);
        if (pillBgSprite != null) Destroy(pillBgSprite.texture);
        if (cursorRingSprite != null) Destroy(cursorRingSprite.texture);
        if (hoverTickClip != null) Destroy(hoverTickClip);
        if (selectClickClip != null) Destroy(selectClickClip);
    }

    private void ResolveReferences()
    {
        if (libraryController == null)
            libraryController = FindFirstObjectByType<MemoryLibraryController>(FindObjectsInactive.Include);

        if (xrOrigin == null)
        {
            XROrigin origin = FindFirstObjectByType<XROrigin>(FindObjectsInactive.Include);
            if (origin != null)
                xrOrigin = origin.transform;
        }

        if (headCamera == null)
            headCamera = Camera.main;
    }

    private void HandleLibraryUpdated()
    {
        if (gameObject.activeInHierarchy && referencesLoaded)
            StartCoroutine(LoadReferenceTargetsCoroutine());
    }

    private IEnumerator InitializePipelineCoroutine()
    {
        yield return StartCoroutine(LoadReferenceTargetsCoroutine());
        referencesLoaded = true;

        yield return StartCoroutine(EnsureQuestCameraPermissionsCoroutine());
        if (!permissionsReady)
            yield break;

        StartPassthroughWebCam();
    }

    private IEnumerator EnsureQuestCameraPermissionsCoroutine()
    {
#if UNITY_ANDROID && !UNITY_EDITOR
        string[] required = { "android.permission.CAMERA", "horizonos.permission.HEADSET_CAMERA" };
        bool missing = false;
        for (int i = 0; i < required.Length; i++)
        {
            if (!Permission.HasUserAuthorizedPermission(required[i]))
            {
                missing = true;
                Permission.RequestUserPermission(required[i]);
            }
        }

        if (missing)
        {
            float waited = 0f;
            while (waited < 12f)
            {
                bool allGranted = true;
                for (int i = 0; i < required.Length; i++)
                {
                    if (!Permission.HasUserAuthorizedPermission(required[i]))
                    {
                        allGranted = false;
                        break;
                    }
                }

                if (allGranted)
                    break;

                waited += 0.25f;
                yield return new WaitForSeconds(0.25f);
            }
        }

        permissionsReady = Permission.HasUserAuthorizedPermission("android.permission.CAMERA");
        if (!permissionsReady)
        {
            Debug.LogWarning("[PhotobookPhotoRecognizer] Camera permission was not granted; photobook recognition is paused.");
            yield break;
        }
#else
        permissionsReady = true;
        yield return null;
#endif
    }

    private void StartPassthroughWebCam()
    {
        if (cameraStarted)
            return;

        WebCamDevice[] devices = WebCamTexture.devices;
        if (devices == null || devices.Length == 0)
        {
            Debug.LogWarning("[PhotobookPhotoRecognizer] No WebCamDevice exposed on this device.");
            return;
        }

        string chosenDevice = devices[0].name;
        for (int i = 0; i < devices.Length; i++)
        {
            string lower = devices[i].name != null ? devices[i].name.ToLowerInvariant() : string.Empty;
            if (lower.Contains("passthrough") || lower.Contains("rear") || lower.Contains("back"))
            {
                chosenDevice = devices[i].name;
                break;
            }
        }

        webCam = new WebCamTexture(chosenDevice, requestedCameraWidth, requestedCameraHeight, 30);
        webCam.Play();
        cameraStarted = true;
        Debug.Log($"[PhotobookPhotoRecognizer] Started WebCamTexture '{chosenDevice}' ({requestedCameraWidth}x{requestedCameraHeight}).");
    }

    private IEnumerator LoadReferenceTargetsCoroutine()
    {
        if (libraryController == null)
            yield break;

        matcher.ClearReferences();
        IReadOnlyList<MemoryLibraryController.MemoryEntry> entries = libraryController.Memories;
        if (entries == null || entries.Count == 0)
            yield break;

        int registered = 0;
        for (int i = 0; i < entries.Count; i++)
        {
            MemoryLibraryController.MemoryEntry entry = entries[i];
            if (string.IsNullOrWhiteSpace(entry.referenceImagePath))
                continue;

            string uri = BuildStreamingAssetsUri(entry.referenceImagePath);
            using UnityWebRequest req = UnityWebRequestTexture.GetTexture(uri, true);
            yield return req.SendWebRequest();

            if (req.result != UnityWebRequest.Result.Success)
            {
                Debug.LogWarning($"[PhotobookPhotoRecognizer] Failed loading reference '{entry.referenceImagePath}': {req.error}");
                continue;
            }

            Texture2D tex = DownloadHandlerTexture.GetContent(req);
            if (tex == null)
                continue;

            byte[] gray = ExtractBottomUpGrayscaleFromTexture(tex, referenceMaxDimension, out int rw, out int rh);
            Destroy(tex);

            if (gray != null && matcher.RegisterReference(i, gray, rw, rh, entry.physicalWidthMeters))
            {
                EnsureSlot(i, entry, (float)rw / rh);
                registered++;
            }
        }

        Debug.Log($"[PhotobookPhotoRecognizer] Registered {registered} printed photograph target(s).");
    }

    private void DispatchMatchTaskIfReady()
    {
        if (!permissionsReady || webCam == null || !webCam.isPlaying)
            return;

        if (activeMatchTask != null || matcher.ReferenceCount == 0 || headCamera == null)
            return;

        if (Time.unscaledTime - lastMatchDispatchTime < recognitionIntervalSeconds)
            return;

        if (!webCam.didUpdateThisFrame || webCam.width < 64 || webCam.height < 64)
            return;

        int srcW = webCam.width;
        int srcH = webCam.height;
        int neededPixels = srcW * srcH;
        if (rawCamPixels == null || rawCamPixels.Length != neededPixels)
            rawCamPixels = new Color32[neededPixels];

        webCam.GetPixels32(rawCamPixels);

        int dstW = Mathf.Clamp(matcherFrameWidth, 160, srcW);
        int dstH = Mathf.Max(64, Mathf.RoundToInt(srcH * ((float)dstW / srcW)));
        if (grayMatchBuffer == null || matchBufferW != dstW || matchBufferH != dstH)
        {
            matchBufferW = dstW;
            matchBufferH = dstH;
            grayMatchBuffer = new byte[dstW * dstH];
        }

        bool flipY = webCam.videoVerticallyMirrored;
        float xScale = (float)srcW / dstW;
        float yScale = (float)srcH / dstH;

        for (int y = 0; y < dstH; y++)
        {
            int sy = Mathf.Clamp(Mathf.FloorToInt((y + 0.5f) * yScale), 0, srcH - 1);
            if (flipY)
                sy = (srcH - 1) - sy;

            int srcRow = sy * srcW;
            int dstRow = y * dstW;

            for (int x = 0; x < dstW; x++)
            {
                int sx = Mathf.Clamp(Mathf.FloorToInt((x + 0.5f) * xScale), 0, srcW - 1);
                Color32 c = rawCamPixels[srcRow + sx];
                grayMatchBuffer[dstRow + x] = (byte)((c.r * 77 + c.g * 150 + c.b * 29) >> 8);
            }
        }

        // Snapshot head camera pose at exact capture instant for accurate async 3D reconstruction
        snapshotCamPos = headCamera.transform.position;
        snapshotCamRot = headCamera.transform.rotation;
        lastMatchDispatchTime = Time.unscaledTime;

        byte[] taskBuffer = new byte[grayMatchBuffer.Length];
        Buffer.BlockCopy(grayMatchBuffer, 0, taskBuffer, 0, taskBuffer.Length);
        int w = dstW;
        int h = dstH;

        activeMatchTask = Task.Run(() => matcher.MatchFrame(taskBuffer, w, h));
    }

    private void ConsumeCompletedMatchTask()
    {
        if (activeMatchTask == null || !activeMatchTask.IsCompleted)
            return;

        List<PhotobookFeatureMatcher.DetectionResult> detections = null;
        if (activeMatchTask.Status == TaskStatus.RanToCompletion)
            detections = activeMatchTask.Result;
        else if (activeMatchTask.Exception != null)
            Debug.LogWarning($"[PhotobookPhotoRecognizer] Matcher task error: {activeMatchTask.Exception.InnerException?.Message}");

        activeMatchTask = null;
        if (detections == null || detections.Count == 0)
            return;

        for (int i = 0; i < detections.Count; i++)
        {
            PhotobookFeatureMatcher.DetectionResult det = detections[i];
            if (!TryReconstructPhotoPose(det, out Vector3 worldPos, out Quaternion worldRot))
                continue;

            if (!slotsByMemoryIndex.TryGetValue(det.memoryIndex, out TrackedPhotoSlot slot))
            {
                IReadOnlyList<MemoryLibraryController.MemoryEntry> memories = libraryController != null ? libraryController.Memories : null;
                if (memories == null || det.memoryIndex < 0 || det.memoryIndex >= memories.Count)
                    continue;
                slot = EnsureSlot(det.memoryIndex, memories[det.memoryIndex], det.aspectRatio);
            }

            slot.aspectRatio = det.aspectRatio;
            slot.targetPos = worldPos;
            slot.targetRot = worldRot;
            slot.lastSeenTime = Time.unscaledTime;
            slot.visible = true;

            if (!slot.hasInitializedPose)
            {
                slot.currentPos = worldPos;
                slot.currentRot = worldRot;
                slot.hasInitializedPose = true;
            }
        }
    }

    private bool TryReconstructPhotoPose(
        PhotobookFeatureMatcher.DetectionResult det,
        out Vector3 worldPos,
        out Quaternion worldRot)
    {
        worldPos = Vector3.zero;
        worldRot = Quaternion.identity;

        if (det.cornersUV == null || det.cornersUV.Length < 4 || matchBufferH <= 0)
            return false;

        float aspect = (float)matchBufferW / matchBufferH;
        float tanHalfH = Mathf.Tan(cameraHorizontalFovDeg * 0.5f * Mathf.Deg2Rad);
        float tanHalfV = tanHalfH / Mathf.Max(0.25f, aspect);

        Vector3 RayForUV(Vector2 uv)
        {
            float nx = uv.x * 2f - 1f;
            float ny = uv.y * 2f - 1f;
            Vector3 localDir = new Vector3(nx * tanHalfH, ny * tanHalfV, 1f).normalized;
            return snapshotCamRot * localDir;
        }

        Vector3 r0 = RayForUV(det.cornersUV[0]); // bottom-left
        Vector3 r1 = RayForUV(det.cornersUV[1]); // bottom-right
        Vector3 r2 = RayForUV(det.cornersUV[2]); // top-right
        Vector3 r3 = RayForUV(det.cornersUV[3]); // top-left

        Vector2 midBottomUV = (det.cornersUV[0] + det.cornersUV[1]) * 0.5f;
        Vector2 midTopUV = (det.cornersUV[2] + det.cornersUV[3]) * 0.5f;
        Vector2 midLeftUV = (det.cornersUV[0] + det.cornersUV[3]) * 0.5f;
        Vector2 midRightUV = (det.cornersUV[1] + det.cornersUV[2]) * 0.5f;
        Vector2 centerUV = (midBottomUV + midTopUV) * 0.5f;

        Vector3 rayLeft = RayForUV(midLeftUV);
        Vector3 rayRight = RayForUV(midRightUV);
        Vector3 rayCenter = RayForUV(centerUV);

        float angleSpanRad = Vector3.Angle(rayLeft, rayRight) * Mathf.Deg2Rad;
        if (angleSpanRad < 0.03f)
            return false;

        // Estimate center distance from physical printed width and horizontal chord angle
        float physicalWidth = det.physicalWidthMeters > 0.01f ? det.physicalWidthMeters : 0.18f;
        float dist = physicalWidth / (2f * Mathf.Tan(angleSpanRad * 0.5f));
        dist = Mathf.Clamp(dist, minTableDepthMeters, maxTableDepthMeters);

        // Anchor to horizontal table plane at estimated hit point
        Vector3 roughCenter = snapshotCamPos + rayCenter * dist;
        float tableY = roughCenter.y;

        Vector3 p0 = IntersectRayHorizontalPlane(snapshotCamPos, r0, tableY, roughCenter + Vector3.left * 0.05f);
        Vector3 p1 = IntersectRayHorizontalPlane(snapshotCamPos, r1, tableY, roughCenter + Vector3.right * 0.05f);
        Vector3 p3 = IntersectRayHorizontalPlane(snapshotCamPos, r3, tableY, roughCenter + Vector3.forward * 0.05f);

        Vector3 rightDir = Vector3.ProjectOnPlane(p1 - p0, Vector3.up);
        if (rightDir.sqrMagnitude < 1e-6f)
            rightDir = Vector3.ProjectOnPlane(snapshotCamRot * Vector3.right, Vector3.up);
        rightDir.Normalize();

        Vector3 topDir = Vector3.ProjectOnPlane(p3 - p0, Vector3.up);
        // Orthonormalize topDir along the horizontal plane perpendicular to rightDir
        topDir = Vector3.ProjectOnPlane(topDir, rightDir);
        if (topDir.sqrMagnitude < 1e-6f)
            topDir = Vector3.Cross(rightDir, Vector3.up);
        else
            topDir.Normalize();

        // Enforce right-handed table orientation where -Z faces Vector3.up
        if (Vector3.Dot(Vector3.Cross(rightDir, topDir), Vector3.up) < 0f)
            topDir = -topDir;

        worldPos = roughCenter + Vector3.up * 0.002f;
        worldRot = Quaternion.LookRotation(-Vector3.up, topDir);
        return true;
    }

    private static Vector3 IntersectRayHorizontalPlane(
        Vector3 rayOrigin,
        Vector3 rayDir,
        float planeY,
        Vector3 fallback)
    {
        if (Mathf.Abs(rayDir.y) < 0.04f)
            return fallback;

        float t = (planeY - rayOrigin.y) / rayDir.y;
        if (t <= 0.05f || t > 3.5f)
            return fallback;

        return rayOrigin + rayDir * t;
    }

    private void UpdateSlotTransformsAndVisibility()
    {
        float now = Time.unscaledTime;
        float tLerp = 1f - Mathf.Exp(-poseSmoothSpeed * Time.deltaTime);

        foreach (var kv in slotsByMemoryIndex)
        {
            TrackedPhotoSlot slot = kv.Value;
            bool shouldShow = slot.visible && (now - slot.lastSeenTime) <= trackingTimeoutSeconds;
            if (!shouldShow)
            {
                slot.visible = false;
                if (slot.root.activeSelf)
                    slot.root.SetActive(false);
                slot.hoveredByRay = false;
                continue;
            }

            if (!slot.root.activeSelf)
                slot.root.SetActive(true);

            slot.currentPos = Vector3.Lerp(slot.currentPos, slot.targetPos, tLerp);
            slot.currentRot = Quaternion.Slerp(slot.currentRot, slot.targetRot, tLerp);
            slot.root.transform.SetPositionAndRotation(slot.currentPos, slot.currentRot);

            float widthMm = slot.physicalWidthMeters * 1000f;
            float heightMm = widthMm / Mathf.Max(0.25f, slot.aspectRatio);
            slot.canvasRect.sizeDelta = new Vector2(widthMm, heightMm);

            bool isActiveMemory = libraryController != null &&
                                  libraryController.IsMemoryVisible &&
                                  libraryController.ActiveIndex == slot.memoryIndex;

            // Subtle breathing glow when recognized; brighter solid highlight when hovered or active
            float pulse = 0.72f + 0.28f * Mathf.Sin(now * 3.2f);
            Color borderColor;
            if (slot.hoveredByRay)
                borderColor = new Color(1f, 1f, 1f, 1f);
            else if (isActiveMemory)
                borderColor = new Color(0.75f, 0.92f, 1f, 0.95f);
            else
                borderColor = new Color(1f, 1f, 1f, 0.65f * pulse);

            slot.borderImage.color = borderColor;

            if (slot.labelText != null)
            {
                slot.labelText.text = isActiveMemory
                    ? $"{slot.displayName}  ·  Active"
                    : slot.hoveredByRay
                        ? $"Pinch or Tap  ·  {slot.displayName}"
                        : slot.displayName;
            }
        }
    }

    private void UpdatePhotoSelection()
    {
        bool hasRay = TryGetRightHandRay(out Ray rightRay, out bool rightPinching);
        bool pinchJustPressed = rightPinching && !prevRightPinch;
        prevRightPinch = rightPinching;

        TrackedPhotoSlot bestRaySlot = null;
        float bestRayDist = float.MaxValue;
        Vector3 bestHitWorld = Vector3.zero;

        bool fingertipNearPhoto = false;
        bool hasLeftTip = TryGetIndexTipWorld(true, out Vector3 leftTip);
        bool hasRightTip = TryGetIndexTipWorld(false, out Vector3 rightTip);

        foreach (var kv in slotsByMemoryIndex)
        {
            TrackedPhotoSlot slot = kv.Value;
            slot.hoveredByRay = false;
            if (!slot.visible || slot.root == null || !slot.root.activeSelf)
                continue;

            // 1. Check right-hand ray intersection against the printed photo quad
            if (hasRay && TryIntersectPhotoSlot(rightRay, slot, out float dist, out Vector3 hitPoint))
            {
                if (dist < bestRayDist)
                {
                    bestRayDist = dist;
                    bestRaySlot = slot;
                    bestHitWorld = hitPoint;
                }
            }

            // 2. Check direct index-finger tap (either hand)
            if (hasLeftTip && EvaluateIndexTap(leftTip, slot, ref slot.fingerArmedLeft, ref fingertipNearPhoto))
                TriggerPhotoSelection(slot, isLeftHand: true);

            if (hasRightTip && EvaluateIndexTap(rightTip, slot, ref slot.fingerArmedRight, ref fingertipNearPhoto))
                TriggerPhotoSelection(slot, isLeftHand: false);
        }

        if (bestRaySlot != null)
        {
            bestRaySlot.hoveredByRay = true;

            if (hoveredMemoryIndex != bestRaySlot.memoryIndex)
            {
                hoveredMemoryIndex = bestRaySlot.memoryIndex;
                TriggerHoverFeedback(bestRaySlot.currentPos, isLeftHand: false);
            }

            UpdateRayCursor(true, bestHitWorld, bestRaySlot.currentRot, rightPinching);

            if (pinchJustPressed)
                TriggerPhotoSelection(bestRaySlot, isLeftHand: false);
        }
        else
        {
            hoveredMemoryIndex = -1;
            UpdateRayCursor(false, Vector3.zero, Quaternion.identity, false);
        }

        IsInteractingWithPhoto = bestRaySlot != null || fingertipNearPhoto;
    }

    private bool EvaluateIndexTap(
        Vector3 fingerWorldPos,
        TrackedPhotoSlot slot,
        ref bool fingerArmed,
        ref bool nearPhotoFlag)
    {
        Vector3 local = slot.root.transform.InverseTransformPoint(fingerWorldPos);
        float halfW = slot.physicalWidthMeters * 0.5f + tapPlanarMarginMeters;
        float halfH = (slot.physicalWidthMeters / Mathf.Max(0.25f, slot.aspectRatio)) * 0.5f + tapPlanarMarginMeters;

        // Recall -Z in local slot space points UP out of the table surface
        float heightAbovePage = -local.z;
        bool withinPlanarBounds = Mathf.Abs(local.x) <= halfW && Mathf.Abs(local.y) <= halfH;

        if (withinPlanarBounds && heightAbovePage > -0.02f && heightAbovePage <= 0.14f)
            nearPhotoFlag = true;

        if (!fingerArmed)
        {
            if (!withinPlanarBounds || heightAbovePage >= tapReleaseDistanceMeters)
                fingerArmed = true;
            return false;
        }

        if (withinPlanarBounds && heightAbovePage >= -0.015f && heightAbovePage <= tapTriggerDistanceMeters)
        {
            fingerArmed = false;
            return true;
        }

        return false;
    }

    private bool TryIntersectPhotoSlot(Ray ray, TrackedPhotoSlot slot, out float hitDistance, out Vector3 hitPoint)
    {
        hitDistance = 0f;
        hitPoint = Vector3.zero;

        Transform t = slot.root.transform;
        float denom = Vector3.Dot(t.forward, ray.direction);
        if (Mathf.Abs(denom) < 0.0001f)
            return false;

        float enter = Vector3.Dot(t.position - ray.origin, t.forward) / denom;
        if (enter <= 0.04f || enter > maxRayDistance)
            return false;

        Vector3 point = ray.origin + ray.direction * enter;
        Vector3 local = t.InverseTransformPoint(point);

        float halfW = slot.physicalWidthMeters * 0.5f + 0.01f;
        float halfH = (slot.physicalWidthMeters / Mathf.Max(0.25f, slot.aspectRatio)) * 0.5f + 0.01f;
        if (Mathf.Abs(local.x) > halfW || Mathf.Abs(local.y) > halfH)
            return false;

        hitDistance = enter;
        hitPoint = point;
        return true;
    }

    private void TriggerPhotoSelection(TrackedPhotoSlot slot, bool isLeftHand)
    {
        if (Time.unscaledTime - lastSelectionTime < selectionCooldownSeconds)
            return;

        lastSelectionTime = Time.unscaledTime;

        TriggerSelectFeedback(slot.currentPos, isLeftHand);

        if (libraryController == null)
            return;

        // Place the reconstructed memory just above and slightly behind the printed photo,
        // facing the user's headset while preserving MLSharp's 180-degree Z orientation.
        Vector3 photoUp = slot.currentRot * Vector3.up;
        Vector3 splatPos = slot.currentPos
                         + Vector3.up * splatElevationMeters
                         + photoUp * splatForwardOffsetMeters;

        Vector3 lookDir = headCamera != null
            ? Vector3.ProjectOnPlane(headCamera.transform.position - splatPos, Vector3.up)
            : -photoUp;

        if (lookDir.sqrMagnitude < 1e-5f)
            lookDir = Vector3.forward;

        Quaternion splatRot = Quaternion.LookRotation(lookDir.normalized, Vector3.up) * Quaternion.Euler(0f, 0f, 180f);
        libraryController.SelectMemoryAtPose(slot.memoryIndex, splatPos, splatRot);
    }

    private TrackedPhotoSlot EnsureSlot(int memoryIndex, MemoryLibraryController.MemoryEntry entry, float aspectRatio)
    {
        if (slotsByMemoryIndex.TryGetValue(memoryIndex, out TrackedPhotoSlot existing))
            return existing;

        float widthMeters = entry.physicalWidthMeters > 0.01f ? entry.physicalWidthMeters : 0.18f;
        float safeAspect = Mathf.Max(0.3f, aspectRatio);

        GameObject root = new GameObject($"RecognizedPhoto_{memoryIndex}_{entry.displayName}", typeof(RectTransform));
        root.transform.SetParent(transform, false);
        root.SetActive(false);

        Canvas canvas = root.AddComponent<Canvas>();
        canvas.renderMode = RenderMode.WorldSpace;

        RectTransform canvasRect = root.GetComponent<RectTransform>();
        canvasRect.sizeDelta = new Vector2(widthMeters * 1000f, (widthMeters / safeAspect) * 1000f);
        canvasRect.localScale = Vector3.one * 0.001f; // 1 canvas unit = 1 mm

        // Glowing minimal white rounded border around the printed photograph
        GameObject borderGo = new GameObject("GlowBorder", typeof(RectTransform));
        borderGo.transform.SetParent(root.transform, false);
        RectTransform borderRect = borderGo.GetComponent<RectTransform>();
        borderRect.anchorMin = Vector2.zero;
        borderRect.anchorMax = Vector2.one;
        borderRect.offsetMin = new Vector2(-4f, -4f);
        borderRect.offsetMax = new Vector2(4f, 4f);

        Image borderImg = borderGo.AddComponent<Image>();
        borderImg.sprite = roundedBorderSprite;
        borderImg.type = Image.Type.Sliced;
        borderImg.raycastTarget = false;
        borderImg.color = new Color(1f, 1f, 1f, 0.85f);

        // Minimal frosted dark pill badge floating along the top edge
        GameObject pillGo = new GameObject("LabelPill", typeof(RectTransform));
        pillGo.transform.SetParent(root.transform, false);
        RectTransform pillRect = pillGo.GetComponent<RectTransform>();
        pillRect.anchorMin = new Vector2(0.5f, 1f);
        pillRect.anchorMax = new Vector2(0.5f, 1f);
        pillRect.pivot = new Vector2(0.5f, 0f);
        pillRect.anchoredPosition = new Vector2(0f, 8f);
        pillRect.sizeDelta = new Vector2(150f, 24f);

        Image pillBg = pillGo.AddComponent<Image>();
        pillBg.sprite = pillBgSprite;
        pillBg.type = Image.Type.Sliced;
        pillBg.raycastTarget = false;
        pillBg.color = new Color(0.06f, 0.07f, 0.09f, 0.84f);

        GameObject labelGo = new GameObject("LabelText", typeof(RectTransform));
        labelGo.transform.SetParent(pillGo.transform, false);
        RectTransform labelRect = labelGo.GetComponent<RectTransform>();
        labelRect.anchorMin = Vector2.zero;
        labelRect.anchorMax = Vector2.one;
        labelRect.offsetMin = new Vector2(10f, 2f);
        labelRect.offsetMax = new Vector2(-10f, -2f);

        TextMeshProUGUI labelText = labelGo.AddComponent<TextMeshProUGUI>();
        labelText.text = entry.displayName;
        labelText.fontSize = 11f;
        labelText.fontStyle = FontStyles.Bold;
        labelText.alignment = TextAlignmentOptions.Center;
        labelText.color = Color.white;
        labelText.enableAutoSizing = true;
        labelText.fontSizeMin = 7f;
        labelText.fontSizeMax = 11f;
        labelText.raycastTarget = false;

        TrackedPhotoSlot slot = new TrackedPhotoSlot
        {
            memoryIndex = memoryIndex,
            displayName = string.IsNullOrWhiteSpace(entry.displayName) ? $"Memory {memoryIndex + 1}" : entry.displayName,
            physicalWidthMeters = widthMeters,
            aspectRatio = safeAspect,
            root = root,
            canvas = canvas,
            canvasRect = canvasRect,
            borderImage = borderImg,
            pillBackground = pillBg,
            labelText = labelText
        };

        slotsByMemoryIndex[memoryIndex] = slot;
        return slot;
    }

    private void CreateRayCursor()
    {
        rayCursorObj = new GameObject("PhotobookRayCursor", typeof(RectTransform));
        rayCursorObj.transform.SetParent(transform, false);

        rayCursorCanvas = rayCursorObj.AddComponent<Canvas>();
        rayCursorCanvas.renderMode = RenderMode.WorldSpace;
        rayCursorCanvas.sortingOrder = 10;

        RectTransform rt = rayCursorObj.GetComponent<RectTransform>();
        rt.sizeDelta = new Vector2(22f, 22f);
        rt.localScale = Vector3.one * 0.001f;

        rayCursorImage = rayCursorObj.AddComponent<Image>();
        rayCursorImage.sprite = cursorRingSprite;
        rayCursorImage.raycastTarget = false;
        rayCursorImage.color = new Color(1f, 1f, 1f, 0.92f);

        rayCursorObj.SetActive(false);
    }

    private void UpdateRayCursor(bool visible, Vector3 hitPos, Quaternion planeRot, bool pinching)
    {
        if (rayCursorObj == null)
            return;

        if (!visible)
        {
            if (rayCursorObj.activeSelf)
                rayCursorObj.SetActive(false);
            return;
        }

        if (!rayCursorObj.activeSelf)
            rayCursorObj.SetActive(true);

        Vector3 offset = planeRot * new Vector3(0f, 0f, -0.004f);
        rayCursorObj.transform.SetPositionAndRotation(hitPos + offset, planeRot);

        float scale = pinching ? 0.00078f : 0.001f;
        rayCursorObj.transform.localScale = Vector3.one * scale;
        rayCursorImage.color = pinching ? new Color(0.55f, 0.85f, 1f, 1f) : new Color(1f, 1f, 1f, 0.92f);
    }

    private void RefreshHandSubsystem()
    {
        if (handSubsystem != null && handSubsystem.running)
            return;

        if (Time.unscaledTime < nextSubsystemPollTime)
            return;

        nextSubsystemPollTime = Time.unscaledTime + 1f;
        handSubsystems.Clear();
        SubsystemManager.GetSubsystems(handSubsystems);

        for (int i = 0; i < handSubsystems.Count; i++)
        {
            if (handSubsystems[i].running)
            {
                handSubsystem = handSubsystems[i];
                return;
            }
        }
    }

    private bool TryGetIndexTipWorld(bool leftHand, out Vector3 worldPos)
    {
        worldPos = Vector3.zero;
        if (handSubsystem == null || !handSubsystem.running)
            return false;

        XRHand hand = leftHand ? handSubsystem.leftHand : handSubsystem.rightHand;
        if (!hand.isTracked)
            return false;

        XRHandJoint tip = hand.GetJoint(XRHandJointID.IndexTip);
        if (!tip.TryGetPose(out Pose pose))
            return false;

        worldPos = xrOrigin != null ? xrOrigin.TransformPoint(pose.position) : pose.position;
        return true;
    }

    private bool TryGetRightHandRay(out Ray ray, out bool pinching)
    {
        ray = default;
        pinching = false;

        MetaAimHand rightAim = MetaAimHand.right;
        if (rightAim != null)
        {
            MetaAimFlags flags = (MetaAimFlags)(uint)rightAim.aimFlags.ReadValue();
            if ((flags & (MetaAimFlags.Valid | MetaAimFlags.Computed)) != 0)
            {
                Vector3 localPos = rightAim.devicePosition.ReadValue();
                Quaternion localRot = rightAim.deviceRotation.ReadValue();
                Vector3 worldPos = xrOrigin != null ? xrOrigin.TransformPoint(localPos) : localPos;
                Quaternion worldRot = xrOrigin != null ? xrOrigin.rotation * localRot : localRot;

                ray = new Ray(worldPos, worldRot * Vector3.forward);
                pinching = rightAim.indexPressed.isPressed || (flags & MetaAimFlags.IndexPinching) != 0;
                return true;
            }
        }

        if (handSubsystem == null || !handSubsystem.running || !handSubsystem.rightHand.isTracked)
            return false;

        XRHand rightHand = handSubsystem.rightHand;
        if (!rightHand.GetJoint(XRHandJointID.IndexTip).TryGetPose(out Pose indexTip) ||
            !rightHand.GetJoint(XRHandJointID.ThumbTip).TryGetPose(out Pose thumbTip) ||
            !rightHand.GetJoint(XRHandJointID.IndexProximal).TryGetPose(out Pose indexProximal))
        {
            return false;
        }

        Vector3 wTip = xrOrigin != null ? xrOrigin.TransformPoint(indexTip.position) : indexTip.position;
        Vector3 wThumb = xrOrigin != null ? xrOrigin.TransformPoint(thumbTip.position) : thumbTip.position;
        Vector3 wProx = xrOrigin != null ? xrOrigin.TransformPoint(indexProximal.position) : indexProximal.position;

        Vector3 dir = (wTip - wProx).normalized;
        if (dir.sqrMagnitude < 0.001f)
            return false;

        ray = new Ray((wTip + wThumb) * 0.5f, dir);
        pinching = Vector3.Distance(wTip, wThumb) < 0.03f;
        return true;
    }

    private void TriggerHoverFeedback(Vector3 worldPos, bool isLeftHand)
    {
        SendXRImpulse(isLeftHand ? XRNode.LeftHand : XRNode.RightHand, hoverHapticAmplitude, hoverHapticDuration);
        if (spatialAudioSource != null && hoverTickClip != null)
        {
            spatialAudioSource.transform.position = worldPos;
            spatialAudioSource.PlayOneShot(hoverTickClip, 0.35f);
        }
    }

    private void TriggerSelectFeedback(Vector3 worldPos, bool isLeftHand)
    {
        SendXRImpulse(isLeftHand ? XRNode.LeftHand : XRNode.RightHand, selectHapticAmplitude, selectHapticDuration);
        if (spatialAudioSource != null && selectClickClip != null)
        {
            spatialAudioSource.transform.position = worldPos;
            spatialAudioSource.PlayOneShot(selectClickClip, 0.65f);
        }
    }

    private void SendXRImpulse(XRNode node, float amplitude, float duration)
    {
        inputDevices.Clear();
        InputDevices.GetDevicesAtXRNode(node, inputDevices);
        for (int i = 0; i < inputDevices.Count; i++)
        {
            if (inputDevices[i].TryGetHapticCapabilities(out HapticCapabilities caps) && caps.supportsImpulse)
                inputDevices[i].SendHapticImpulse(0u, amplitude, duration);
        }
    }

    private void CreateOverlayAssets()
    {
        roundedBorderSprite = CreateHollowRoundedBorderSprite(64, 16, 4);
        pillBgSprite = CreateSolidRoundedSprite(48, 12);
        cursorRingSprite = CreateRingCursorSprite(64);
    }

    private void CreateSpatialAudio()
    {
        GameObject audioObj = new GameObject("PhotobookSpatialAudio");
        audioObj.transform.SetParent(transform, false);
        spatialAudioSource = audioObj.AddComponent<AudioSource>();
        spatialAudioSource.playOnAwake = false;
        spatialAudioSource.spatialBlend = 1f;
        spatialAudioSource.minDistance = 0.2f;
        spatialAudioSource.maxDistance = 3f;

        hoverTickClip = CreateTactileClip("PhotobookHoverTick", 0.012f, 920f, 1400f);
        selectClickClip = CreateTactileClip("PhotobookSelectClick", 0.032f, 520f, 1180f);
    }

    private static string BuildStreamingAssetsUri(string relativePath)
    {
        string cleanRel = relativePath.Replace('\\', '/').TrimStart('/');
        string basePath = Application.streamingAssetsPath.Replace('\\', '/').TrimEnd('/');
        string combined = $"{basePath}/{cleanRel}";
        if (combined.StartsWith("jar:", StringComparison.OrdinalIgnoreCase) ||
            combined.StartsWith("http", StringComparison.OrdinalIgnoreCase) ||
            combined.StartsWith("file://", StringComparison.OrdinalIgnoreCase))
        {
            return combined;
        }
        return "file://" + combined;
    }

    private static byte[] ExtractBottomUpGrayscaleFromTexture(Texture2D source, int maxDim, out int dstW, out int dstH)
    {
        int srcW = source.width;
        int srcH = source.height;
        float scale = Mathf.Min(1f, (float)maxDim / Mathf.Max(srcW, srcH));
        dstW = Mathf.Max(64, Mathf.RoundToInt(srcW * scale));
        dstH = Mathf.Max(64, Mathf.RoundToInt(srcH * scale));

        RenderTexture rt = RenderTexture.GetTemporary(dstW, dstH, 0, RenderTextureFormat.ARGB32);
        RenderTexture prev = RenderTexture.active;
        Graphics.Blit(source, rt);
        RenderTexture.active = rt;

        Texture2D readable = new Texture2D(dstW, dstH, TextureFormat.RGBA32, false);
        readable.ReadPixels(new Rect(0, 0, dstW, dstH), 0, 0);
        readable.Apply(false, false);

        RenderTexture.active = prev;
        RenderTexture.ReleaseTemporary(rt);

        Color32[] pixels = readable.GetPixels32();
        Destroy(readable);

        byte[] gray = new byte[pixels.Length];
        for (int i = 0; i < pixels.Length; i++)
        {
            Color32 c = pixels[i];
            gray[i] = (byte)((c.r * 77 + c.g * 150 + c.b * 29) >> 8);
        }
        return gray;
    }

    private static Sprite CreateHollowRoundedBorderSprite(int size, int cornerRadius, int thickness)
    {
        Texture2D tex = new Texture2D(size, size, TextureFormat.RGBA32, false)
        {
            wrapMode = TextureWrapMode.Clamp,
            filterMode = FilterMode.Bilinear
        };

        Color32[] pixels = new Color32[size * size];
        float half = (size - 1) * 0.5f;
        float r = cornerRadius;
        float b = half - r;

        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                float px = Mathf.Abs(x - half) - b;
                float py = Mathf.Abs(y - half) - b;
                float outside = Mathf.Sqrt(Mathf.Max(px, 0f) * Mathf.Max(px, 0f) + Mathf.Max(py, 0f) * Mathf.Max(py, 0f));
                float inside = Mathf.Min(Mathf.Max(px, py), 0f);
                float signedDist = outside + inside - r;

                // Crisp ring at signedDist in [-thickness, 0] with soft 1.5px glow
                float outerAlpha = Mathf.Clamp01(0.75f - signedDist);
                float innerCutoff = Mathf.Clamp01(signedDist + thickness + 1f);
                byte alpha = (byte)Mathf.RoundToInt(Mathf.Min(outerAlpha, innerCutoff) * 255f);
                pixels[y * size + x] = new Color32(255, 255, 255, alpha);
            }
        }

        tex.SetPixels32(pixels);
        tex.Apply();

        float border = cornerRadius + 2;
        return Sprite.Create(
            tex,
            new Rect(0, 0, size, size),
            new Vector2(0.5f, 0.5f),
            100f,
            0,
            SpriteMeshType.FullRect,
            new Vector4(border, border, border, border));
    }

    private static Sprite CreateSolidRoundedSprite(int size, int radius)
    {
        Texture2D tex = new Texture2D(size, size, TextureFormat.RGBA32, false)
        {
            wrapMode = TextureWrapMode.Clamp,
            filterMode = FilterMode.Bilinear
        };

        Color32[] pixels = new Color32[size * size];
        float half = (size - 1) * 0.5f;
        float b = half - radius;

        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                float px = Mathf.Abs(x - half) - b;
                float py = Mathf.Abs(y - half) - b;
                float dist = Mathf.Sqrt(Mathf.Max(px, 0f) * Mathf.Max(px, 0f) + Mathf.Max(py, 0f) * Mathf.Max(py, 0f))
                           + Mathf.Min(Mathf.Max(px, py), 0f) - radius;
                byte alpha = (byte)Mathf.RoundToInt(Mathf.Clamp01(0.5f - dist) * 255f);
                pixels[y * size + x] = new Color32(255, 255, 255, alpha);
            }
        }

        tex.SetPixels32(pixels);
        tex.Apply();

        return Sprite.Create(
            tex,
            new Rect(0, 0, size, size),
            new Vector2(0.5f, 0.5f),
            100f,
            0,
            SpriteMeshType.FullRect,
            new Vector4(radius, radius, radius, radius));
    }

    private static Sprite CreateRingCursorSprite(int size)
    {
        Texture2D tex = new Texture2D(size, size, TextureFormat.RGBA32, false)
        {
            wrapMode = TextureWrapMode.Clamp,
            filterMode = FilterMode.Bilinear
        };

        Color32[] pixels = new Color32[size * size];
        float center = (size - 1) * 0.5f;
        float outerR = size * 0.44f;
        float innerR = size * 0.30f;

        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                float d = Vector2.Distance(new Vector2(x, y), new Vector2(center, center));
                float aOuter = Mathf.Clamp01((outerR - d) + 0.75f);
                float aInner = Mathf.Clamp01((d - innerR) + 0.75f);
                float centerDot = Mathf.Clamp01((size * 0.11f - d) + 0.75f) * 0.9f;
                float alpha = Mathf.Clamp01(Mathf.Max(Mathf.Min(aOuter, aInner), centerDot));
                pixels[y * size + x] = new Color32(255, 255, 255, (byte)Mathf.RoundToInt(alpha * 255f));
            }
        }

        tex.SetPixels32(pixels);
        tex.Apply();
        return Sprite.Create(tex, new Rect(0, 0, size, size), new Vector2(0.5f, 0.5f), 100f);
    }

    private static AudioClip CreateTactileClip(string clipName, float duration, float baseHz, float overtoneHz)
    {
        const int sampleRate = 24000;
        int count = Mathf.Max(64, Mathf.RoundToInt(sampleRate * duration));
        float[] samples = new float[count];

        for (int i = 0; i < count; i++)
        {
            float t = (float)i / sampleRate;
            float env = Mathf.Exp(-t * 95f);
            samples[i] = env * (0.65f * Mathf.Sin(2f * Mathf.PI * baseHz * t) +
                                0.35f * Mathf.Sin(2f * Mathf.PI * overtoneHz * t));
        }

        AudioClip clip = AudioClip.Create(clipName, count, 1, sampleRate, false);
        clip.SetData(samples, 0);
        return clip;
    }
}
