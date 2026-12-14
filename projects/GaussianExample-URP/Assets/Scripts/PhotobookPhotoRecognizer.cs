using System;
using System.Collections;
using System.Collections.Generic;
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
/// captures headset camera frames via native Android Camera2 (QuestCamera2Source),
/// runs native OpenCV 4.12.0 ORB + RANSAC + solvePnP(IPPE) multi-target matching,
/// spawns a clickable, glowing floating copy of the recognized photograph directly above it,
/// and materializes the corresponding .ply Gaussian Splat right at that spot via
/// right-hand ray+pinch or direct fingertip tap.
/// </summary>
[DisallowMultipleComponent]
public class PhotobookPhotoRecognizer : MonoBehaviour
{
    [Header("References")]
    [SerializeField] private MemoryLibraryController libraryController;
    [SerializeField] private MixedRealityPassthroughSetup passthroughSetup;
    [SerializeField] private Transform xrOrigin;
    [SerializeField] private Camera headCamera;

    [Header("Camera & Matching")]
    [SerializeField] private bool startScanningOnLaunch = false;
    [SerializeField] private int requestedCameraWidth = 800;
    [SerializeField] private int requestedCameraHeight = 600;
    [SerializeField] private float recognitionIntervalSeconds = 0.22f;
    [SerializeField] private float cameraHorizontalFovDeg = 88f;
    [SerializeField] private float trackingTimeoutSeconds = 7.5f;
    [SerializeField, Range(1, 5)] private int framesToConfirm = 1;

    [Header("OpenCV Matching Thresholds")]
    [SerializeField] private int minimumInliers = 14;
    [SerializeField, Range(0f, 0.9f)] private float minimumInlierFraction = 0.0f;
    [SerializeField, Range(0.5f, 0.95f)] private float loweRatio = 0.75f;
    [SerializeField] private float reprojectionPixels = 5.0f;

    [Header("Floating Card Placement")]
    [SerializeField] private float minCardDepthMeters = 0.35f;
    [SerializeField] private float maxCardDepthMeters = 1.6f;
    [SerializeField] private float cardElevationMarginMeters = 0.10f;
    [SerializeField] private float cardPositionDeadzoneMeters = 0.035f;
    [SerializeField] private float poseSmoothSpeed = 10f;
    [SerializeField] private float cardHoverBobAmplitude = 0.006f;
    [SerializeField] private float cardHoverBobSpeed = 2.2f;
    [SerializeField] private float splatForwardOffsetMeters = 0f;

    [Header("Selection & Feedback")]
    [SerializeField] private float maxRayDistance = 2.8f;
    [SerializeField] private float tapTriggerDistanceMeters = 0.045f;
    [SerializeField] private float tapReleaseDistanceMeters = 0.07f;
    [SerializeField] private float tapPlanarMarginMeters = 0.025f;
    [SerializeField] private float selectionCooldownSeconds = 0.55f;
    [SerializeField, Range(0f, 1f)] private float hoverHapticAmplitude = 0.2f;
    [SerializeField] private float hoverHapticDuration = 0.015f;
    [SerializeField, Range(0f, 1f)] private float selectHapticAmplitude = 0.6f;
    [SerializeField] private float selectHapticDuration = 0.045f;

    private struct UnifiedDetection
    {
        public int memoryIndex;
        public int inliers;
        public float aspectRatio;
        public float physicalWidthMeters;
        public bool hasPose;
        public Vector3 tvecOpenCV;
        public Vector2[] cornersTopDownUV; // TL, TR, BR, BL in [0..1]
    }

    private struct MatchTaskOutput
    {
        public List<UnifiedDetection> detections;
        public int bestRawInliers;
        public int debugUnique;
        public int debugStage;
    }

    private class TrackedPhotoSlot
    {
        public int memoryIndex;
        public string displayName;
        public float physicalWidthMeters;
        public float aspectRatio;
        public int confirmStreak;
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
        public float appearAlpha;

        public GameObject root;
        public Canvas canvas;
        public CanvasGroup canvasGroup;
        public RectTransform canvasRect;
        public Image outerGlowImage;
        public RawImage photoImage;
        public Image borderImage;
        public Image pillBackground;
        public TextMeshProUGUI labelText;
        public Texture2D previewTexture;
    }

    private NativePhotoOpenCV nativeMatcher;
    private readonly PhotobookFeatureMatcher fallbackMatcher = new PhotobookFeatureMatcher();
    private readonly QuestCamera2Source cameraSource = new QuestCamera2Source();
    private readonly Dictionary<int, TrackedPhotoSlot> slotsByMemoryIndex = new();
    private readonly List<XRHandSubsystem> handSubsystems = new();
    private readonly List<UnityEngine.XR.InputDevice> inputDevices = new();
    private readonly NativePhotoOpenCV.NativePhotoDetection[] nativeDetectionBuffer = new NativePhotoOpenCV.NativePhotoDetection[8];

    private GameObject worldCardsRoot;
    private Task<MatchTaskOutput> activeMatchTask;
    private Vector3 snapshotCamPos;
    private Quaternion snapshotCamRot;
    private float snapshotFx;
    private float snapshotFy;
    private float snapshotCx;
    private float snapshotCy;
    private int snapshotFrameW;
    private int snapshotFrameH;

    private float lastMatchDispatchTime;
    private float lastSelectionTime = -10f;
    private int lastBestInliers;
    private int lastDebugUnique;
    private int lastDebugStage;
    private bool lastPoseFailed;
    private bool permissionsReady;
    private bool permissionCoroutineRunning;
    private bool referencesLoaded;
    private bool pipelineStarted;
    private bool pipelineInitializing;
    private string initStageStatus = "Scanner idle · Tap to start";
    private bool userScanEnabled;
    private bool appPaused;
    private bool cameraPausedByLifecycle = true;
    private bool prevRightPinch;
    private int hoveredMemoryIndex = -1;

    private XRHandSubsystem handSubsystem;
    private float nextSubsystemPollTime;
    private MemoryPalmMenu palmMenu;

    private Sprite roundedBorderSprite;
    private Sprite outerGlowSprite;
    private Sprite pillBgSprite;
    private Sprite cursorRingSprite;
    private AudioSource spatialAudioSource;
    private AudioClip hoverTickClip;
    private AudioClip selectClickClip;
    private GameObject rayCursorObj;
    private Image rayCursorImage;
    private Canvas rayCursorCanvas;

    /// <summary>
    /// True while the user's right-hand ray hovers a recognized photo card or a fingertip
    /// is inside close interaction proximity of a recognized photo card.
    /// </summary>
    public bool IsInteractingWithPhoto { get; private set; }

    public string DiagnosticStatus { get; private set; } = "Scanner idle · Tap to start";
    public bool IsScanningActive { get; private set; }
    public bool IsInitializing => pipelineInitializing;
    public bool IsUserScanEnabled => userScanEnabled;
    public bool HasCameraPermission => permissionsReady;
    public int RegisteredReferenceCount { get; private set; }

    private void Awake()
    {
        userScanEnabled = startScanningOnLaunch;
        worldCardsRoot = new GameObject("PhotobookFloatingCardsRoot");
        ResolveReferences();
        CreateOverlayAssets();
        CreateSpatialAudio();
        CreateRayCursor();
    }

    private void OnEnable()
    {
        if (libraryController != null)
        {
            libraryController.OnLibraryUpdated += HandleLibraryUpdated;
            libraryController.OnMemoryChanged += HandleMemoryChanged;
            libraryController.OnMemoryClosed += HandleMemoryClosed;
        }
    }

    private void OnDisable()
    {
        if (libraryController != null)
        {
            libraryController.OnLibraryUpdated -= HandleLibraryUpdated;
            libraryController.OnMemoryChanged -= HandleMemoryChanged;
            libraryController.OnMemoryClosed -= HandleMemoryClosed;
        }
    }

    private void Start()
    {
        if (startScanningOnLaunch)
            BeginPipelineIfNeeded();
    }

    private void Update()
    {
        if (!pipelineStarted && !userScanEnabled)
        {
            DiagnosticStatus = initStageStatus;
            IsScanningActive = false;
            IsInteractingWithPhoto = false;
            return;
        }

        ResolveReferences();
        RefreshHandSubsystem();
        UpdateScanningLifecycle();

        ConsumeCompletedMatchTask();
        if (IsScanningActive)
            DispatchMatchTaskIfReady();

        UpdateSlotTransformsAndVisibility();
        UpdatePhotoSelection();
        UpdateDiagnosticStatus();
    }

    private void OnApplicationPause(bool paused)
    {
        appPaused = paused;
        if (paused)
        {
            cameraSource.Pause();
            cameraPausedByLifecycle = true;
        }
    }

    private void OnDestroy()
    {
        cameraSource.Dispose();
        if (activeMatchTask != null && !activeMatchTask.IsCompleted && nativeMatcher != null)
        {
            NativePhotoOpenCV engine = nativeMatcher;
            nativeMatcher = null;
            _ = activeMatchTask.ContinueWith(task =>
            {
                _ = task.Exception;
                engine.Dispose();
            }, TaskScheduler.Default);
        }
        else
        {
            nativeMatcher?.Dispose();
            nativeMatcher = null;
        }

        foreach (var kv in slotsByMemoryIndex)
        {
            if (kv.Value.previewTexture != null)
                Destroy(kv.Value.previewTexture);
        }
        slotsByMemoryIndex.Clear();

        if (worldCardsRoot != null) Destroy(worldCardsRoot);
        if (roundedBorderSprite != null) Destroy(roundedBorderSprite.texture);
        if (outerGlowSprite != null) Destroy(outerGlowSprite.texture);
        if (pillBgSprite != null) Destroy(pillBgSprite.texture);
        if (cursorRingSprite != null) Destroy(cursorRingSprite.texture);
        if (hoverTickClip != null) Destroy(hoverTickClip);
        if (selectClickClip != null) Destroy(selectClickClip);
    }

    public void SetScanningEnabled(bool enabled)
    {
        userScanEnabled = enabled;
        if (enabled)
            BeginPipelineIfNeeded();
        else
            ClearVisibleSlots();
    }

    private void BeginPipelineIfNeeded()
    {
        if (pipelineStarted || pipelineInitializing)
            return;

        StartCoroutine(InitializePipelineCoroutine());
    }

    public void RetryCameraPermission()
    {
        if (permissionCoroutineRunning)
            return;

        StartCoroutine(RetryPermissionAndStartCoroutine());
    }

    private void ResolveReferences()
    {
        if (libraryController == null)
            libraryController = FindFirstObjectByType<MemoryLibraryController>(FindObjectsInactive.Include);

        if (passthroughSetup == null)
            passthroughSetup = FindFirstObjectByType<MixedRealityPassthroughSetup>(FindObjectsInactive.Include);

        if (xrOrigin == null)
        {
            XROrigin origin = FindFirstObjectByType<XROrigin>(FindObjectsInactive.Include);
            if (origin != null)
                xrOrigin = origin.transform;
        }

        if (headCamera == null)
            headCamera = Camera.main;

        if (palmMenu == null)
            palmMenu = FindFirstObjectByType<MemoryPalmMenu>(FindObjectsInactive.Include);
    }

    private void HandleLibraryUpdated()
    {
        if (gameObject.activeInHierarchy && referencesLoaded)
            StartCoroutine(LoadReferenceTargetsCoroutine());
    }

    private void HandleMemoryChanged(int _)
    {
        if (libraryController != null && libraryController.IsMemoryVisible)
            ClearVisibleSlots();
    }

    private void HandleMemoryClosed()
    {
        if (pipelineStarted)
            userScanEnabled = true;
    }

    private IEnumerator InitializePipelineCoroutine()
    {
        pipelineStarted = true;
        pipelineInitializing = true;

        initStageStatus = "1/4 Init OpenCV…";
        yield return null;

        if (nativeMatcher == null)
        {
            Task<NativePhotoOpenCV> initTask = Task.Run(() => new NativePhotoOpenCV());
            yield return new WaitUntil(() => initTask.IsCompleted);

            if (initTask.Status == TaskStatus.RanToCompletion && initTask.Result != null && initTask.Result.IsAvailable)
            {
                nativeMatcher = initTask.Result;
            }
            else
            {
                string reason = initTask.Status == TaskStatus.RanToCompletion
                    ? initTask.Result?.UnavailableReason
                    : initTask.Exception?.InnerException?.Message;
                initTask.Result?.Dispose();
                Debug.Log($"[PhotobookPhotoRecognizer] Native OpenCV unavailable ({reason}); using pure-C# fallback.");
            }
        }

        initStageStatus = "2/4 Loading refs…";
        yield return null;
        yield return StartCoroutine(LoadReferenceTargetsCoroutine());
        referencesLoaded = true;

        initStageStatus = "3/4 Camera perm…";
        yield return null;
        yield return StartCoroutine(EnsureQuestCameraPermissionsCoroutine());

        initStageStatus = permissionsReady ? "4/4 Opening cam…" : "Headset camera perm denied";
        pipelineInitializing = false;
    }

    private IEnumerator RetryPermissionAndStartCoroutine()
    {
        yield return StartCoroutine(EnsureQuestCameraPermissionsCoroutine());
    }

    private IEnumerator EnsureQuestCameraPermissionsCoroutine()
    {
        permissionCoroutineRunning = true;
#if UNITY_ANDROID && !UNITY_EDITOR
        const string headsetPerm = "horizonos.permission.HEADSET_CAMERA";
        const string androidCamPerm = "android.permission.CAMERA";

        var missingPerms = new List<string>(2);
        if (!Permission.HasUserAuthorizedPermission(headsetPerm))
            missingPerms.Add(headsetPerm);
        if (!Permission.HasUserAuthorizedPermission(androidCamPerm))
            missingPerms.Add(androidCamPerm);

        if (missingPerms.Count > 0)
        {
            Permission.RequestUserPermissions(missingPerms.ToArray());
            float waited = 0f;
            while (waited < 15f)
            {
                if (Permission.HasUserAuthorizedPermission(headsetPerm))
                    break;

                waited += 0.25f;
                yield return new WaitForSeconds(0.25f);
            }
        }

        permissionsReady = Permission.HasUserAuthorizedPermission(headsetPerm);
        if (!permissionsReady)
        {
            Debug.LogWarning("[PhotobookPhotoRecognizer] horizonos.permission.HEADSET_CAMERA not granted; photobook recognition paused.");
            DiagnosticStatus = "Headset camera permission required";
        }
#else
        permissionsReady = true;
        yield return null;
#endif
        permissionCoroutineRunning = false;
    }

    private bool ShouldScanNow(out string pauseReason)
    {
        if (appPaused)
        {
            pauseReason = "Paused";
            return false;
        }

        if (!referencesLoaded)
        {
            pauseReason = "Loading references…";
            return false;
        }

        if (!permissionsReady)
        {
            pauseReason = "Camera permission required";
            return false;
        }

        if (!userScanEnabled)
        {
            pauseReason = "Paused · Manual";
            return false;
        }

        if (passthroughSetup != null && passthroughSetup.CurrentMode == MixedRealityPassthroughSetup.EnvironmentMode.BlackBox)
        {
            pauseReason = "Paused · Black Box";
            return false;
        }

        if (libraryController != null && libraryController.IsMemoryVisible)
        {
            pauseReason = "Paused · Memory Open";
            return false;
        }

        if (RegisteredReferenceCount == 0)
        {
            pauseReason = "No reference photos";
            return false;
        }

        pauseReason = string.Empty;
        return true;
    }

    private void UpdateScanningLifecycle()
    {
        bool shouldScan = ShouldScanNow(out _);
        IsScanningActive = shouldScan;

        if (!shouldScan)
        {
            if (!cameraPausedByLifecycle)
            {
                cameraSource.Pause();
                cameraPausedByLifecycle = true;
            }
            ClearVisibleSlots();
            return;
        }

        if (cameraPausedByLifecycle)
        {
            cameraSource.Resume(requestedCameraWidth, requestedCameraHeight);
            cameraPausedByLifecycle = false;
        }
    }

    private void ClearVisibleSlots()
    {
        foreach (var kv in slotsByMemoryIndex)
        {
            TrackedPhotoSlot slot = kv.Value;
            slot.visible = false;
            slot.hoveredByRay = false;
            slot.confirmStreak = 0;
            slot.appearAlpha = 0f;
            slot.hasInitializedPose = false;
            if (slot.root != null && slot.root.activeSelf)
                slot.root.SetActive(false);
        }
        hoveredMemoryIndex = -1;
        IsInteractingWithPhoto = false;
        UpdateRayCursor(false, Vector3.zero, Quaternion.identity, false);
    }

    private IEnumerator LoadReferenceTargetsCoroutine()
    {
        if (libraryController == null)
            yield break;

        nativeMatcher?.Clear();
        fallbackMatcher.ClearReferences();
        RegisteredReferenceCount = 0;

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
            using UnityWebRequest req = UnityWebRequest.Get(uri);
            yield return req.SendWebRequest();

            if (req.result != UnityWebRequest.Result.Success)
            {
                Debug.LogWarning($"[PhotobookPhotoRecognizer] Failed loading reference '{entry.referenceImagePath}': {req.error}");
                continue;
            }

            byte[] rawBytes = req.downloadHandler.data;
            if (rawBytes == null || rawBytes.Length == 0)
                continue;

            int exifOrientation = ReadJpegExifOrientation(rawBytes);
            Texture2D tex = new Texture2D(2, 2, TextureFormat.RGBA32, false);
            if (!tex.LoadImage(rawBytes, false))
            {
                Destroy(tex);
                Debug.LogWarning($"[PhotobookPhotoRecognizer] Could not decode reference '{entry.referenceImagePath}'.");
                continue;
            }
            yield return null;

            int maxDim = nativeMatcher != null ? 800 : 420;
            Color32[] topDownRgba = ExtractTopDownRgbaFromTexture(tex, maxDim, out int rw, out int rh);
            Destroy(tex);
            yield return null;

            if (topDownRgba == null || topDownRgba.Length == 0)
                continue;

            int idx = i;
            float physWidth = entry.physicalWidthMeters;
            NativePhotoOpenCV engine = nativeMatcher;
            PhotobookFeatureMatcher fallback = fallbackMatcher;
            int curW = rw;
            int curH = rh;

            Task<(bool ok, int outW, int outH, Color32[] previewBottomUp)> indexTask = Task.Run(() =>
            {
                Color32[] uprightTopDown = exifOrientation != 1
                    ? RotateBufferExif(topDownRgba, ref curW, ref curH, exifOrientation)
                    : topDownRgba;

                byte[] grayTopDown = RgbaToGrayscale(uprightTopDown);
                bool ok = engine != null
                    ? engine.AddReferenceGray(idx, grayTopDown, curW, curH, physWidth)
                    : fallback.RegisterReference(idx, FlipVertical(grayTopDown, curW, curH), curW, curH, physWidth);

                Color32[] previewBottomUp = ok ? FlipVertical(uprightTopDown, curW, curH) : null;
                return (ok, curW, curH, previewBottomUp);
            });

            yield return new WaitUntil(() => indexTask.IsCompleted);

            if (indexTask.Status == TaskStatus.RanToCompletion && indexTask.Result.ok)
            {
                int finalW = indexTask.Result.outW;
                int finalH = indexTask.Result.outH;

                Texture2D previewTex = new Texture2D(finalW, finalH, TextureFormat.RGBA32, false)
                {
                    wrapMode = TextureWrapMode.Clamp,
                    filterMode = FilterMode.Bilinear
                };
                previewTex.SetPixels32(indexTask.Result.previewBottomUp);
                previewTex.Apply(false, true);

                TrackedPhotoSlot slot = EnsureSlot(i, entry, (float)finalW / finalH);
                if (slot.previewTexture != null)
                    Destroy(slot.previewTexture);
                slot.previewTexture = previewTex;
                if (slot.photoImage != null)
                    slot.photoImage.texture = previewTex;

                registered++;
                Debug.Log($"[PhotobookPhotoRecognizer] Registered ref[{i}] '{entry.displayName}' ({finalW}x{finalH}, exif={exifOrientation}).");
            }
        }

        RegisteredReferenceCount = registered;
        Debug.Log($"[PhotobookPhotoRecognizer] Registered {registered} reference photo(s) via {(nativeMatcher != null ? "Native OpenCV" : "C# fallback")}.");
    }

    private void DispatchMatchTaskIfReady()
    {
        if (activeMatchTask != null || RegisteredReferenceCount == 0 || headCamera == null)
            return;

        if (Time.unscaledTime - lastMatchDispatchTime < recognitionIntervalSeconds)
            return;

        lastMatchDispatchTime = Time.unscaledTime;

        if (!cameraSource.TryAcquireLatestFrame(out byte[] frameGray, out int w, out int h, out _))
            return;

        Vector3 headPos = headCamera.transform.position;
        Quaternion headRot = headCamera.transform.rotation;

        // Validate Quest Camera2 extrinsics so an unexpected axis flip never places cards behind the head.
        if (cameraSource.TryGetExtrinsics(out Vector3 localCamPos, out Quaternion localCamRot) &&
            localCamPos.sqrMagnitude < 0.04f &&
            Vector3.Dot(localCamRot * Vector3.forward, Vector3.forward) > 0.85f)
        {
            snapshotCamPos = headPos + headRot * localCamPos;
            snapshotCamRot = headRot * localCamRot;
        }
        else
        {
            snapshotCamPos = headPos + headRot * new Vector3(-0.032f, 0f, 0.01f);
            snapshotCamRot = headRot;
        }

        if (!cameraSource.TryGetIntrinsics(out snapshotFx, out snapshotFy, out snapshotCx, out snapshotCy))
        {
            float halfFovRad = cameraHorizontalFovDeg * 0.5f * Mathf.Deg2Rad;
            snapshotFx = (w * 0.5f) / Mathf.Max(0.1f, Mathf.Tan(halfFovRad));
            snapshotFy = snapshotFx;
            snapshotCx = w * 0.5f;
            snapshotCy = h * 0.5f;
        }

        snapshotFrameW = w;
        snapshotFrameH = h;
        lastMatchDispatchTime = Time.unscaledTime;

        if (nativeMatcher != null)
        {
            byte[] taskBuffer = new byte[w * h];
            Buffer.BlockCopy(frameGray, 0, taskBuffer, 0, taskBuffer.Length);

            float fx = snapshotFx;
            float fy = snapshotFy;
            float cx = snapshotCx;
            float cy = snapshotCy;
            int minInl = minimumInliers;
            float minFrac = minimumInlierFraction;
            float ratio = loweRatio;
            float reproj = reprojectionPixels;
            NativePhotoOpenCV engine = nativeMatcher;
            NativePhotoOpenCV.NativePhotoDetection[] detBuf = nativeDetectionBuffer;
            IReadOnlyList<MemoryLibraryController.MemoryEntry> memoriesSnapshot = libraryController != null ? libraryController.Memories : null;

            activeMatchTask = Task.Run(() => RunNativeMatch(
                engine, taskBuffer, w, h, fx, fy, cx, cy,
                minInl, minFrac, ratio, reproj, detBuf, memoriesSnapshot));
        }
        else
        {
            byte[] bottomUp = FlipVertical(frameGray, w, h);
            activeMatchTask = Task.Run(() => RunFallbackMatch(bottomUp, w, h));
        }
    }

    private static MatchTaskOutput RunNativeMatch(
        NativePhotoOpenCV engine,
        byte[] grayTopDown,
        int w,
        int h,
        float fx,
        float fy,
        float cx,
        float cy,
        int minInliers,
        float minFraction,
        float ratio,
        float reprojectionPx,
        NativePhotoOpenCV.NativePhotoDetection[] detBuf,
        IReadOnlyList<MemoryLibraryController.MemoryEntry> memories)
    {
        var output = new MatchTaskOutput
        {
            detections = new List<UnifiedDetection>(),
            bestRawInliers = 0
        };

        int count = engine.MatchMultiGray(
            grayTopDown, w, h, fx, fy, cx, cy,
            minInliers, minFraction, ratio, reprojectionPx,
            detBuf, out int bestRaw);

        engine.GetLastDebug(out int dbgUnique, out int dbgInliers, out int dbgStage);
        output.bestRawInliers = Mathf.Max(bestRaw, dbgInliers);
        output.debugUnique = dbgUnique;
        output.debugStage = dbgStage;
        if (count <= 0)
            return output;

        for (int i = 0; i < count; i++)
        {
            NativePhotoOpenCV.NativePhotoDetection nd = detBuf[i];
            float physWidth = 0.18f;
            if (memories != null && nd.id >= 0 && nd.id < memories.Count && memories[nd.id].physicalWidthMeters > 0.01f)
                physWidth = memories[nd.id].physicalWidthMeters;

            Vector2[] corners = new Vector2[4]
            {
                new Vector2(nd.u0, nd.v0),
                new Vector2(nd.u1, nd.v1),
                new Vector2(nd.u2, nd.v2),
                new Vector2(nd.u3, nd.v3)
            };

            output.detections.Add(new UnifiedDetection
            {
                memoryIndex = nd.id,
                inliers = nd.inliers,
                aspectRatio = nd.aspectRatio,
                physicalWidthMeters = physWidth,
                hasPose = nd.hasPose == 1,
                tvecOpenCV = new Vector3(nd.tx, nd.ty, nd.tz),
                cornersTopDownUV = corners
            });
        }

        return output;
    }

    private MatchTaskOutput RunFallbackMatch(byte[] grayBottomUp, int w, int h)
    {
        var output = new MatchTaskOutput
        {
            detections = new List<UnifiedDetection>(),
            bestRawInliers = 0
        };

        List<PhotobookFeatureMatcher.DetectionResult> raw = fallbackMatcher.MatchFrame(grayBottomUp, w, h);
        for (int i = 0; i < raw.Count; i++)
        {
            var r = raw[i];
            if (r.inlierCount > output.bestRawInliers)
                output.bestRawInliers = r.inlierCount;

            Vector2[] tdCorners = new Vector2[4];
            tdCorners[0] = new Vector2(r.cornersUV[3].x, 1f - r.cornersUV[3].y);
            tdCorners[1] = new Vector2(r.cornersUV[2].x, 1f - r.cornersUV[2].y);
            tdCorners[2] = new Vector2(r.cornersUV[1].x, 1f - r.cornersUV[1].y);
            tdCorners[3] = new Vector2(r.cornersUV[0].x, 1f - r.cornersUV[0].y);

            output.detections.Add(new UnifiedDetection
            {
                memoryIndex = r.memoryIndex,
                inliers = r.inlierCount,
                aspectRatio = r.aspectRatio,
                physicalWidthMeters = r.physicalWidthMeters,
                hasPose = false,
                cornersTopDownUV = tdCorners
            });
        }

        return output;
    }

    private void ConsumeCompletedMatchTask()
    {
        if (activeMatchTask == null || !activeMatchTask.IsCompleted)
            return;

        MatchTaskOutput output = default;
        if (activeMatchTask.Status == TaskStatus.RanToCompletion)
            output = activeMatchTask.Result;
        else if (activeMatchTask.Exception != null)
            Debug.LogWarning($"[PhotobookPhotoRecognizer] Matcher task error: {activeMatchTask.Exception.InnerException?.Message}");

        activeMatchTask = null;
        lastBestInliers = output.bestRawInliers;
        lastDebugUnique = output.debugUnique;
        lastDebugStage = output.debugStage;
        lastPoseFailed = false;

        if (!IsScanningActive)
            return;

        HashSet<int> matchedIds = new HashSet<int>();
        if (output.detections != null)
        {
            for (int i = 0; i < output.detections.Count; i++)
            {
                UnifiedDetection det = output.detections[i];
                if (!TryComputeFloatingCardPose(det, out Vector3 worldPos, out Quaternion worldRot))
                {
                    lastPoseFailed = true;
                    continue;
                }

                if (!slotsByMemoryIndex.TryGetValue(det.memoryIndex, out TrackedPhotoSlot slot))
                {
                    IReadOnlyList<MemoryLibraryController.MemoryEntry> memories = libraryController != null ? libraryController.Memories : null;
                    if (memories == null || det.memoryIndex < 0 || det.memoryIndex >= memories.Count)
                        continue;
                    slot = EnsureSlot(det.memoryIndex, memories[det.memoryIndex], det.aspectRatio);
                }

                matchedIds.Add(det.memoryIndex);
                slot.confirmStreak = Mathf.Min(framesToConfirm + 2, slot.confirmStreak + 1);
                if (!slot.visible && slot.confirmStreak < framesToConfirm)
                    continue;

                slot.aspectRatio = det.aspectRatio;
                slot.lastSeenTime = Time.unscaledTime;

                if (!slot.hasInitializedPose)
                {
                    slot.targetPos = worldPos;
                    slot.targetRot = worldRot;
                    slot.currentPos = worldPos;
                    slot.currentRot = worldRot;
                    slot.hasInitializedPose = true;
                }
                else
                {
                    if (Vector3.Distance(slot.targetPos, worldPos) > cardPositionDeadzoneMeters)
                        slot.targetPos = worldPos;
                    slot.targetRot = worldRot;
                }

                slot.visible = true;
            }
        }

        foreach (var kv in slotsByMemoryIndex)
        {
            if (!matchedIds.Contains(kv.Key) && !kv.Value.visible)
                kv.Value.confirmStreak = 0;
        }
    }

    private bool TryComputeFloatingCardPose(
        UnifiedDetection det,
        out Vector3 cardPos,
        out Quaternion cardRot)
    {
        cardPos = Vector3.zero;
        cardRot = Quaternion.identity;

        Vector3 camForward = snapshotCamRot * Vector3.forward;
        Vector3 photoWorldPos = Vector3.zero;
        bool hasPhotoPos = false;

        if (det.hasPose && det.tvecOpenCV.z >= 0.25f && det.tvecOpenCV.z <= 2.2f)
        {
            Vector3 localCenter = new Vector3(det.tvecOpenCV.x, -det.tvecOpenCV.y, det.tvecOpenCV.z);
            photoWorldPos = snapshotCamPos + snapshotCamRot * localCenter;
            hasPhotoPos = Vector3.Dot(photoWorldPos - snapshotCamPos, camForward) > 0.25f;
        }

        if (!hasPhotoPos)
        {
            if (det.cornersTopDownUV == null || det.cornersTopDownUV.Length < 4 || snapshotFrameW <= 0 || snapshotFrameH <= 0)
                return false;

            Vector3 RayForTopDownUV(Vector2 uv)
            {
                float px = uv.x * snapshotFrameW;
                float py = uv.y * snapshotFrameH;
                float x = (px - snapshotCx) / Mathf.Max(1f, snapshotFx);
                float y = (snapshotCy - py) / Mathf.Max(1f, snapshotFy);
                return snapshotCamRot * new Vector3(x, y, 1f).normalized;
            }

            Vector2 midLeftUV = (det.cornersTopDownUV[0] + det.cornersTopDownUV[3]) * 0.5f;
            Vector2 midRightUV = (det.cornersTopDownUV[1] + det.cornersTopDownUV[2]) * 0.5f;
            Vector2 centerUV = (midLeftUV + midRightUV) * 0.5f;

            Vector3 rayLeft = RayForTopDownUV(midLeftUV);
            Vector3 rayRight = RayForTopDownUV(midRightUV);
            Vector3 rayCenter = RayForTopDownUV(centerUV);

            float angleSpanRad = Vector3.Angle(rayLeft, rayRight) * Mathf.Deg2Rad;
            float physicalWidth = det.physicalWidthMeters > 0.01f ? det.physicalWidthMeters : 0.18f;
            float dist = angleSpanRad >= 0.03f
                ? Mathf.Clamp(physicalWidth / (2f * Mathf.Tan(angleSpanRad * 0.5f)), minCardDepthMeters, maxCardDepthMeters)
                : 0.75f;

            photoWorldPos = snapshotCamPos + rayCenter * dist;
        }

        Vector3 toPhoto = photoWorldPos - snapshotCamPos;
        float distFromCam = toPhoto.magnitude;
        if (distFromCam < 0.05f)
            photoWorldPos = snapshotCamPos + camForward * 0.75f;
        else
            photoWorldPos = snapshotCamPos + (toPhoto / distFromCam) * Mathf.Clamp(distFromCam, minCardDepthMeters, maxCardDepthMeters);

        float widthM = det.physicalWidthMeters > 0.01f ? det.physicalWidthMeters : 0.18f;
        float heightM = widthM / Mathf.Max(0.3f, det.aspectRatio);

        // Float the glowing copy directly above the recognized photo, facing the user cleanly.
        cardPos = photoWorldPos + Vector3.up * (heightM * 0.55f + cardElevationMarginMeters);

        Vector3 awayFromUser = cardPos - snapshotCamPos;
        awayFromUser.y *= 0.35f;
        if (awayFromUser.sqrMagnitude < 1e-5f)
            awayFromUser = camForward;

        cardRot = Quaternion.LookRotation(awayFromUser.normalized, Vector3.up);
        return true;
    }

    private void UpdateSlotTransformsAndVisibility()
    {
        float now = Time.unscaledTime;
        float tLerp = 1f - Mathf.Exp(-poseSmoothSpeed * Time.deltaTime);

        foreach (var kv in slotsByMemoryIndex)
        {
            TrackedPhotoSlot slot = kv.Value;
            if (!IsScanningActive)
            {
                slot.visible = false;
                slot.appearAlpha = 0f;
                if (slot.root.activeSelf)
                    slot.root.SetActive(false);
                slot.hoveredByRay = false;
                slot.confirmStreak = 0;
                continue;
            }

            if (slot.visible && (now - slot.lastSeenTime) > trackingTimeoutSeconds)
            {
                slot.visible = false;
                slot.confirmStreak = 0;
            }

            float targetAlpha = slot.visible ? 1f : 0f;
            slot.appearAlpha = Mathf.MoveTowards(slot.appearAlpha, targetAlpha, Time.deltaTime * (slot.visible ? 5.5f : 3.5f));

            if (!slot.visible && slot.appearAlpha <= 0.01f)
            {
                if (slot.root.activeSelf)
                    slot.root.SetActive(false);
                slot.hoveredByRay = false;
                slot.hasInitializedPose = false;
                continue;
            }

            if (!slot.root.activeSelf)
                slot.root.SetActive(true);

            slot.currentPos = Vector3.Lerp(slot.currentPos, slot.targetPos, tLerp);
            slot.currentRot = Quaternion.Slerp(slot.currentRot, slot.targetRot, tLerp);

            float bobOffset = Mathf.Sin(now * cardHoverBobSpeed + slot.memoryIndex) * cardHoverBobAmplitude;
            slot.root.transform.SetPositionAndRotation(slot.currentPos + Vector3.up * bobOffset, slot.currentRot);

            float scaleBoost = slot.hoveredByRay ? 1.045f : 1.0f;
            float animScale = Mathf.Lerp(0.88f, 1.0f, slot.appearAlpha) * scaleBoost;
            slot.root.transform.localScale = Vector3.one * (0.001f * animScale);

            if (slot.canvasGroup != null)
                slot.canvasGroup.alpha = slot.appearAlpha;

            float widthMm = slot.physicalWidthMeters * 1000f;
            float heightMm = widthMm / Mathf.Max(0.3f, slot.aspectRatio);
            slot.canvasRect.sizeDelta = new Vector2(widthMm, heightMm);

            float pulse = 0.78f + 0.22f * Mathf.Sin(now * 3.0f);
            if (slot.borderImage != null)
            {
                slot.borderImage.color = slot.hoveredByRay
                    ? new Color(0.65f, 0.92f, 1f, 1f)
                    : new Color(1f, 1f, 1f, 0.92f * pulse);
            }

            if (slot.outerGlowImage != null)
            {
                slot.outerGlowImage.color = slot.hoveredByRay
                    ? new Color(0.45f, 0.85f, 1f, 0.58f)
                    : new Color(0.85f, 0.95f, 1f, 0.36f * pulse);
            }

            if (slot.labelText != null)
            {
                slot.labelText.text = slot.hoveredByRay
                    ? $"Open {slot.displayName}"
                    : $"{slot.displayName}  ·  Pinch or Tap";
            }
        }
    }

    private void UpdatePhotoSelection()
    {
        if (!IsScanningActive || (palmMenu != null && palmMenu.IsInteractingWithMenu))
        {
            IsInteractingWithPhoto = false;
            hoveredMemoryIndex = -1;
            UpdateRayCursor(false, Vector3.zero, Quaternion.identity, false);
            return;
        }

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

            if (hasRay && TryIntersectPhotoSlot(rightRay, slot, out float dist, out Vector3 hitPoint))
            {
                if (dist < bestRayDist)
                {
                    bestRayDist = dist;
                    bestRaySlot = slot;
                    bestHitWorld = hitPoint;
                }
            }

            if (hasLeftTip && EvaluateIndexTap(leftTip, slot, ref slot.fingerArmedLeft, ref fingertipNearPhoto))
                TriggerPhotoSelection(slot, isLeftHand: true);

            if (hasRightTip && EvaluateIndexTap(rightTip, slot, ref slot.fingerArmedRight, ref fingertipNearPhoto))
                TriggerPhotoSelection(slot, isLeftHand: false);
        }

        float now = Time.unscaledTime;
        if (bestRaySlot != null)
        {
            bestRaySlot.hoveredByRay = true;
            // Keep the floating copy alive while the user is actively pointing at it.
            bestRaySlot.lastSeenTime = Mathf.Max(bestRaySlot.lastSeenTime, now - trackingTimeoutSeconds + 1.5f);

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
        Transform t = slot.root.transform;
        Vector3 local = Quaternion.Inverse(t.rotation) * (fingerWorldPos - t.position);
        float halfW = slot.physicalWidthMeters * 0.5f + tapPlanarMarginMeters;
        float halfH = (slot.physicalWidthMeters / Mathf.Max(0.3f, slot.aspectRatio)) * 0.5f + tapPlanarMarginMeters;

        // -Z in local canvas space points toward the viewer.
        float distInFront = -local.z;
        bool withinPlanarBounds = Mathf.Abs(local.x) <= halfW && local.y >= -(halfH + 0.045f) && local.y <= halfH;

        if (withinPlanarBounds && distInFront > -0.04f && distInFront <= 0.16f)
        {
            nearPhotoFlag = true;
            slot.lastSeenTime = Mathf.Max(slot.lastSeenTime, Time.unscaledTime - trackingTimeoutSeconds + 1.5f);
        }

        if (!fingerArmed)
        {
            if (!withinPlanarBounds || distInFront >= tapReleaseDistanceMeters)
                fingerArmed = true;
            return false;
        }

        if (withinPlanarBounds && distInFront >= -0.025f && distInFront <= tapTriggerDistanceMeters)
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
        Vector3 local = Quaternion.Inverse(t.rotation) * (point - t.position);

        float halfW = slot.physicalWidthMeters * 0.5f + 0.035f;
        float halfH = (slot.physicalWidthMeters / Mathf.Max(0.3f, slot.aspectRatio)) * 0.5f + 0.035f;
        if (Mathf.Abs(local.x) > halfW || local.y < -(halfH + 0.045f) || local.y > halfH)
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

        // Immediately dissolve/clear the floating copy into the Gaussian Splat.
        slot.visible = false;
        slot.appearAlpha = 0f;
        slot.hoveredByRay = false;
        slot.confirmStreak = 0;
        slot.hasInitializedPose = false;
        if (slot.root != null && slot.root.activeSelf)
            slot.root.SetActive(false);

        hoveredMemoryIndex = -1;
        IsInteractingWithPhoto = false;
        UpdateRayCursor(false, Vector3.zero, Quaternion.identity, false);

        if (libraryController == null)
            return;

        Vector3 flatForward = headCamera != null
            ? Vector3.ProjectOnPlane(headCamera.transform.forward, Vector3.up)
            : Vector3.ProjectOnPlane(slot.currentRot * Vector3.forward, Vector3.up);

        if (flatForward.sqrMagnitude < 1e-5f)
            flatForward = Vector3.forward;

        flatForward.Normalize();

        Vector3 spawnPos = headCamera != null
            ? headCamera.transform.position + flatForward * splatForwardOffsetMeters
            : slot.currentPos;

        Quaternion splatRot = Quaternion.LookRotation(flatForward, Vector3.up) * Quaternion.Euler(0f, 0f, 180f);
        libraryController.SelectMemoryAtPose(slot.memoryIndex, spawnPos, splatRot);
    }

    private void UpdateDiagnosticStatus()
    {
        if (pipelineInitializing || !pipelineStarted)
        {
            DiagnosticStatus = initStageStatus;
            return;
        }

        if (!ShouldScanNow(out string pauseReason))
        {
            DiagnosticStatus = pauseReason;
            return;
        }

        int visibleCount = 0;
        foreach (var kv in slotsByMemoryIndex)
        {
            if (kv.Value.visible)
                visibleCount++;
        }

        cameraSource.PollStatusIfDue();
        string backend = nativeMatcher != null ? "CV" : "C#";
        if (!cameraSource.IsRunning)
        {
            DiagnosticStatus = $"{backend} · 4/4 {cameraSource.Status}";
            return;
        }

        string camLabel = cameraSource.FrameWidth > 0
            ? $"{cameraSource.FrameWidth}×{cameraSource.FrameHeight} #{cameraSource.FrameSequence}"
            : cameraSource.Status;

        string matchLabel = visibleCount > 0
            ? $"{visibleCount} tracked ({lastBestInliers}i)"
            : $"{lastBestInliers}/{lastDebugUnique} s{lastDebugStage}{(lastPoseFailed ? " poseX" : string.Empty)}";

        DiagnosticStatus = $"{backend} · {camLabel} · {matchLabel}";
    }

    private TrackedPhotoSlot EnsureSlot(int memoryIndex, MemoryLibraryController.MemoryEntry entry, float aspectRatio)
    {
        if (slotsByMemoryIndex.TryGetValue(memoryIndex, out TrackedPhotoSlot existing))
            return existing;

        float widthMeters = entry.physicalWidthMeters > 0.01f ? entry.physicalWidthMeters : 0.18f;
        float safeAspect = Mathf.Max(0.3f, aspectRatio);

        GameObject root = new GameObject($"RecognizedPhoto_{memoryIndex}_{entry.displayName}", typeof(RectTransform));
        root.transform.SetParent(worldCardsRoot != null ? worldCardsRoot.transform : null, false);
        root.SetActive(false);

        Canvas canvas = root.AddComponent<Canvas>();
        canvas.renderMode = RenderMode.WorldSpace;
        canvas.sortingOrder = 40;

        CanvasGroup canvasGroup = root.AddComponent<CanvasGroup>();
        canvasGroup.alpha = 0f;

        RectTransform canvasRect = root.GetComponent<RectTransform>();
        canvasRect.sizeDelta = new Vector2(widthMeters * 1000f, (widthMeters / safeAspect) * 1000f);
        canvasRect.localScale = Vector3.one * 0.001f;

        // Soft outer luminous halo
        GameObject haloGo = new GameObject("OuterGlowHalo", typeof(RectTransform));
        haloGo.transform.SetParent(root.transform, false);
        RectTransform haloRect = haloGo.GetComponent<RectTransform>();
        haloRect.anchorMin = Vector2.zero;
        haloRect.anchorMax = Vector2.one;
        haloRect.offsetMin = new Vector2(-22f, -22f);
        haloRect.offsetMax = new Vector2(22f, 22f);

        Image haloImg = haloGo.AddComponent<Image>();
        haloImg.sprite = outerGlowSprite;
        haloImg.type = Image.Type.Sliced;
        haloImg.raycastTarget = false;
        haloImg.color = new Color(0.85f, 0.95f, 1f, 0.36f);

        // Upright glowing copy of the recognized digital photograph
        GameObject photoGo = new GameObject("PhotoCopy", typeof(RectTransform));
        photoGo.transform.SetParent(root.transform, false);
        RectTransform photoRect = photoGo.GetComponent<RectTransform>();
        photoRect.anchorMin = Vector2.zero;
        photoRect.anchorMax = Vector2.one;
        photoRect.offsetMin = Vector2.zero;
        photoRect.offsetMax = Vector2.zero;

        RawImage photoImg = photoGo.AddComponent<RawImage>();
        photoImg.color = Color.white;
        photoImg.raycastTarget = false;

        // Crisp glowing white rounded border frame around the floating copy
        GameObject borderGo = new GameObject("GlowBorder", typeof(RectTransform));
        borderGo.transform.SetParent(root.transform, false);
        RectTransform borderRect = borderGo.GetComponent<RectTransform>();
        borderRect.anchorMin = Vector2.zero;
        borderRect.anchorMax = Vector2.one;
        borderRect.offsetMin = new Vector2(-5f, -5f);
        borderRect.offsetMax = new Vector2(5f, 5f);

        Image borderImg = borderGo.AddComponent<Image>();
        borderImg.sprite = roundedBorderSprite;
        borderImg.type = Image.Type.Sliced;
        borderImg.raycastTarget = false;
        borderImg.color = new Color(1f, 1f, 1f, 0.92f);

        // Frosted dark visionOS action pill centered just below the floating photo
        GameObject pillGo = new GameObject("ActionPill", typeof(RectTransform));
        pillGo.transform.SetParent(root.transform, false);
        RectTransform pillRect = pillGo.GetComponent<RectTransform>();
        pillRect.anchorMin = new Vector2(0.5f, 0f);
        pillRect.anchorMax = new Vector2(0.5f, 0f);
        pillRect.pivot = new Vector2(0.5f, 1f);
        pillRect.anchoredPosition = new Vector2(0f, -10f);
        pillRect.sizeDelta = new Vector2(220f, 32f);

        Image pillBg = pillGo.AddComponent<Image>();
        pillBg.sprite = pillBgSprite;
        pillBg.type = Image.Type.Sliced;
        pillBg.raycastTarget = false;
        pillBg.color = new Color(0.06f, 0.07f, 0.09f, 0.88f);

        GameObject labelGo = new GameObject("LabelText", typeof(RectTransform));
        labelGo.transform.SetParent(pillGo.transform, false);
        RectTransform labelRect = labelGo.GetComponent<RectTransform>();
        labelRect.anchorMin = Vector2.zero;
        labelRect.anchorMax = Vector2.one;
        labelRect.offsetMin = new Vector2(12f, 3f);
        labelRect.offsetMax = new Vector2(-12f, -3f);

        TextMeshProUGUI labelText = labelGo.AddComponent<TextMeshProUGUI>();
        labelText.text = $"{entry.displayName}  ·  Pinch or Tap";
        labelText.fontSize = 12f;
        labelText.fontStyle = FontStyles.Bold;
        labelText.alignment = TextAlignmentOptions.Center;
        labelText.color = Color.white;
        labelText.enableAutoSizing = true;
        labelText.fontSizeMin = 8f;
        labelText.fontSizeMax = 13f;
        labelText.raycastTarget = false;

        TrackedPhotoSlot slot = new TrackedPhotoSlot
        {
            memoryIndex = memoryIndex,
            displayName = string.IsNullOrWhiteSpace(entry.displayName) ? $"Memory {memoryIndex + 1}" : entry.displayName,
            physicalWidthMeters = widthMeters,
            aspectRatio = safeAspect,
            root = root,
            canvas = canvas,
            canvasGroup = canvasGroup,
            canvasRect = canvasRect,
            outerGlowImage = haloImg,
            photoImage = photoImg,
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
        rayCursorObj.transform.SetParent(worldCardsRoot != null ? worldCardsRoot.transform : null, false);

        rayCursorCanvas = rayCursorObj.AddComponent<Canvas>();
        rayCursorCanvas.renderMode = RenderMode.WorldSpace;
        rayCursorCanvas.sortingOrder = 60;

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

        Vector3 offset = planeRot * new Vector3(0f, 0f, -0.005f);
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
        roundedBorderSprite = CreateHollowRoundedBorderSprite(64, 16, 6);
        outerGlowSprite = CreateSoftGlowSprite(64, 22);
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
        string[] segments = cleanRel.Split(new[] { '/' }, StringSplitOptions.RemoveEmptyEntries);
        for (int i = 0; i < segments.Length; i++)
            segments[i] = Uri.EscapeDataString(segments[i]);
        string escapedRel = string.Join("/", segments);

        string basePath = Application.streamingAssetsPath.Replace('\\', '/').TrimEnd('/');
        string combined = string.IsNullOrEmpty(escapedRel) ? basePath : $"{basePath}/{escapedRel}";
        if (combined.StartsWith("jar:", StringComparison.OrdinalIgnoreCase) ||
            combined.StartsWith("http", StringComparison.OrdinalIgnoreCase) ||
            combined.StartsWith("file://", StringComparison.OrdinalIgnoreCase))
        {
            return combined;
        }
        return "file://" + combined;
    }

    private static Color32[] ExtractTopDownRgbaFromTexture(
        Texture2D source,
        int maxDim,
        out int dstW,
        out int dstH)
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

        Color32[] bottomUp = readable.GetPixels32();
        Destroy(readable);
        return FlipVertical(bottomUp, dstW, dstH);
    }

    private static byte[] RgbaToGrayscale(Color32[] rgba)
    {
        byte[] gray = new byte[rgba.Length];
        for (int i = 0; i < rgba.Length; i++)
        {
            Color32 c = rgba[i];
            gray[i] = (byte)((c.r * 77 + c.g * 150 + c.b * 29) >> 8);
        }
        return gray;
    }

    private static T[] FlipVertical<T>(T[] src, int w, int h)
    {
        T[] dst = new T[w * h];
        for (int y = 0; y < h; y++)
            Array.Copy(src, (h - 1 - y) * w, dst, y * w, w);
        return dst;
    }

    private static int ReadJpegExifOrientation(byte[] data)
    {
        if (data == null || data.Length < 12 || data[0] != 0xFF || data[1] != 0xD8)
            return 1;

        int pos = 2;
        while (pos + 3 < data.Length)
        {
            if (data[pos] != 0xFF)
                break;

            byte marker = data[pos + 1];
            if (marker == 0xD9 || marker == 0xDA)
                break;

            if (marker == 0x00 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD8))
            {
                pos += 2;
                continue;
            }

            int segLen = (data[pos + 2] << 8) | data[pos + 3];
            if (segLen < 2 || pos + 2 + segLen > data.Length)
                break;

            if (marker == 0xE1 && segLen >= 16 &&
                data[pos + 4] == (byte)'E' && data[pos + 5] == (byte)'x' &&
                data[pos + 6] == (byte)'i' && data[pos + 7] == (byte)'f' &&
                data[pos + 8] == 0 && data[pos + 9] == 0)
            {
                int tiff = pos + 10;
                int tiffEnd = pos + 2 + segLen;
                if (tiff + 8 > tiffEnd)
                    return 1;

                bool littleEndian = data[tiff] == (byte)'I' && data[tiff + 1] == (byte)'I';
                bool bigEndian = data[tiff] == (byte)'M' && data[tiff + 1] == (byte)'M';
                if (!littleEndian && !bigEndian)
                    return 1;

                ushort ReadU16(int o) => littleEndian
                    ? (ushort)(data[o] | (data[o + 1] << 8))
                    : (ushort)((data[o] << 8) | data[o + 1]);

                uint ReadU32(int o) => littleEndian
                    ? (uint)(data[o] | (data[o + 1] << 8) | (data[o + 2] << 16) | (data[o + 3] << 24))
                    : (uint)((data[o] << 24) | (data[o + 1] << 16) | (data[o + 2] << 8) | data[o + 3]);

                uint ifdOffset = ReadU32(tiff + 4);
                int ifdPos = tiff + (int)ifdOffset;
                if (ifdOffset > int.MaxValue || ifdPos + 2 > tiffEnd)
                    return 1;

                int entryCount = ReadU16(ifdPos);
                int entriesStart = ifdPos + 2;
                for (int e = 0; e < entryCount; e++)
                {
                    int entryPos = entriesStart + e * 12;
                    if (entryPos + 12 > tiffEnd)
                        break;

                    ushort tag = ReadU16(entryPos);
                    if (tag == 0x0112)
                    {
                        int val = ReadU16(entryPos + 8);
                        return (val == 3 || val == 6 || val == 8) ? val : 1;
                    }
                }
                return 1;
            }

            pos += 2 + segLen;
        }

        return 1;
    }

    private static T[] RotateBufferExif<T>(T[] src, ref int w, ref int h, int orientation)
    {
        if (src == null || w <= 0 || h <= 0)
            return src;

        if (orientation == 3)
        {
            T[] dst = new T[src.Length];
            for (int y = 0; y < h; y++)
            {
                int srcRow = y * w;
                int dstRow = (h - 1 - y) * w;
                for (int x = 0; x < w; x++)
                    dst[dstRow + (w - 1 - x)] = src[srcRow + x];
            }
            return dst;
        }

        if (orientation == 6)
        {
            int newW = h;
            int newH = w;
            T[] dst = new T[src.Length];
            for (int y = 0; y < h; y++)
            {
                int srcRow = y * w;
                int dstCol = newW - 1 - y;
                for (int x = 0; x < w; x++)
                    dst[x * newW + dstCol] = src[srcRow + x];
            }
            w = newW;
            h = newH;
            return dst;
        }

        if (orientation == 8)
        {
            int newW = h;
            int newH = w;
            T[] dst = new T[src.Length];
            for (int y = 0; y < h; y++)
            {
                int srcRow = y * w;
                for (int x = 0; x < w; x++)
                    dst[(newH - 1 - x) * newW + y] = src[srcRow + x];
            }
            w = newW;
            h = newH;
            return dst;
        }

        return src;
    }

    private static Sprite CreateSoftGlowSprite(int size, int cornerRadius)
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
        float falloff = Mathf.Max(8f, cornerRadius * 0.9f);

        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                float px = Mathf.Abs(x - half) - b;
                float py = Mathf.Abs(y - half) - b;
                float outside = Mathf.Sqrt(Mathf.Max(px, 0f) * Mathf.Max(px, 0f) + Mathf.Max(py, 0f) * Mathf.Max(py, 0f));
                float inside = Mathf.Min(Mathf.Max(px, py), 0f);
                float signedDist = outside + inside - (r - falloff);

                float alpha = signedDist <= 0f ? 1f : Mathf.Pow(Mathf.Clamp01(1f - signedDist / falloff), 2.2f);
                pixels[y * size + x] = new Color32(255, 255, 255, (byte)Mathf.RoundToInt(alpha * 255f));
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
