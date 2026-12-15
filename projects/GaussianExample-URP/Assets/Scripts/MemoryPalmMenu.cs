using System;
using System.Collections.Generic;
using TMPro;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.UI;
using UnityEngine.XR.Hands;

/// <summary>
/// Apple / visionOS-inspired floating glass control panel anchored above the user's left palm.
/// Appears when the left palm faces the user and supports direct right-hand index-tip poke taps:
/// - Environment toggle: Passthrough (Mixed Reality) vs Black Box (Virtual Void)
/// - Memory selector: Switch between .ply scenes in MemoryLibraryController
/// - Quick actions: Replay Reveal and Reset Scale/Pose
/// </summary>
public class MemoryPalmMenu : MonoBehaviour
{
    [Header("Controllers")]
    [SerializeField] private MixedRealityPassthroughSetup passthroughSetup;
    [SerializeField] private MemoryLibraryController libraryController;
    [SerializeField] private MemoryHandTransformController transformController;
    [SerializeField] private MemoryOpacityController opacityController;
    [SerializeField] private MemoryMaterialisationController materialisationController;
    [SerializeField] private PhotobookPhotoRecognizer photobookRecognizer;
    [SerializeField] private LocalizedSoundController soundController;
    [SerializeField] private Transform xrOrigin;

    [Header("Palm Placement & Visibility")]
    [SerializeField] private Vector3 palmOffset = new Vector3(0f, 0.095f, 0.03f);
    [SerializeField] private float panelScale = 0.00055f;
    [SerializeField, Range(0f, 1f)] private float palmFacingThreshold = 0.25f;
    [SerializeField] private float palmGraceDuration = 0.35f;
    [SerializeField] private float followSmoothness = 14f;
    [SerializeField] private float fadeSpeed = 10f;

    [Header("Ray Selection (Right Hand)")]
    [SerializeField] private float maxRayDistance = 1.6f;
    [SerializeField] private float raySmoothing = 18f;
    [SerializeField] private float pinchStartDistance = 0.032f;
    [SerializeField] private float pinchReleaseDistance = 0.05f;
    [SerializeField] private bool showRayBeam = false;
    [SerializeField] private Color rayColorIdle = new Color(1f, 1f, 1f, 0.35f);
    [SerializeField] private Color rayColorHover = new Color(1f, 1f, 1f, 0.85f);
    [SerializeField] private float tapCooldown = 0.35f;

    [Header("Haptic & Tactile Feedback")]
    [SerializeField] private bool enableHaptics = true;
    [SerializeField, Range(0f, 1f)] private float hoverHapticAmplitude = 0.12f;
    [SerializeField] private float hoverHapticDuration = 0.015f;
    [SerializeField, Range(0f, 1f)] private float selectHapticAmplitude = 0.38f;
    [SerializeField] private float selectHapticDuration = 0.045f;
    [SerializeField] private bool enableTactileClickAudio = true;
    [SerializeField, Range(0f, 1f)] private float clickAudioVolume = 0.45f;

    [Header("Editor Preview (No Headset)")]
    [SerializeField] private bool previewInEditorWithoutXR = true;
    [SerializeField] private Vector3 editorCameraOffset = new Vector3(-0.14f, -0.04f, 0.48f);

    [Header("Memory List Pagination")]
    [SerializeField] private int memoriesPerPage = 5;

    private bool editorMenuVisible = true;

    private sealed class PokeButton
    {
        public RectTransform rect;
        public Image background;
        public TextMeshProUGUI label;
        public Action onClick;
        public Func<bool> isSelected;
        public Color baseColor;
        public Color selectedColor;
        public Color hoverColor;
        public Color baseTextColor;
        public Color selectedTextColor;
        public float pressAnim;
    }

    private static readonly List<XRHandSubsystem> s_HandSubsystems = new();
    private XRHandSubsystem handSubsystem;

    private Canvas menuCanvas;
    private CanvasGroup canvasGroup;
    private RectTransform rootRect;
    private Transform cursorTransform;
    private Image cursorImage;

    private readonly List<PokeButton> buttons = new();
    private readonly List<PokeButton> memoryButtons = new();
    private readonly List<int> slotMemoryIndices = new();

    private TextMeshProUGUI pageIndicatorLabel;
    private PokeButton scannerActionButton;
    private TextMeshProUGUI scannerStatusLabel;
    private PokeButton soundToggleButton;
    private TextMeshProUGUI volumeValueLabel;
    private int currentPage;

    private Sprite roundedPanelSprite;
    private Sprite roundedOutlineSprite;
    private Sprite roundedPillSprite;
    private Sprite circlePointerSprite;
    private bool isPinned;
    private float currentAlpha;
    private float lastTapTime;
    private bool wasPinching;
    private bool wasRayPinching;
    private float palmGraceTimer;
    private bool menuPlacedOnce;

    // Right-hand ray & feedback
    private LineRenderer rayLine;
    private Material rayMat;
    private Vector3 smoothedRayOrigin;
    private Vector3 smoothedRayDir = Vector3.forward;
    private bool rayInitialized;
    private PokeButton hoveredButton;
    private float cursorPulseAnim;

    private AudioSource feedbackAudioSource;
    private AudioClip hoverTickClip;
    private AudioClip selectClickClip;

    public bool IsInteractingWithMenu { get; private set; }

    // Apple / visionOS color palette
    private static readonly Color ColGlassBg = new Color(0.085f, 0.092f, 0.115f, 0.86f);
    private static readonly Color ColGlassBorder = new Color(1f, 1f, 1f, 0.18f);
    private static readonly Color ColTrackBg = new Color(1f, 1f, 1f, 0.10f);
    private static readonly Color ColPillIdle = new Color(1f, 1f, 1f, 0.08f);
    private static readonly Color ColPillHover = new Color(1f, 1f, 1f, 0.22f);
    private static readonly Color ColPillSelected = new Color(1f, 1f, 1f, 0.94f);
    private static readonly Color ColAccentBlue = new Color(0.04f, 0.52f, 1f, 0.90f);
    private static readonly Color ColTextPrimary = new Color(0.97f, 0.98f, 1f, 1f);
    private static readonly Color ColTextSecondary = new Color(0.75f, 0.78f, 0.84f, 0.85f);
    private static readonly Color ColTextDark = new Color(0.08f, 0.09f, 0.11f, 1f);
    private static readonly Color ColQuitIdle = new Color(0.85f, 0.22f, 0.22f, 0.30f);
    private static readonly Color ColQuitHover = new Color(0.95f, 0.26f, 0.26f, 0.58f);

    private void Awake()
    {
        ResolveReferences();
        libraryController?.RefreshFromStreamingAssets();
        BuildSprites();
        BuildAppleGlassUI();
        BuildRayVisuals();
        BuildFeedbackAudio();
    }

    private void OnDestroy()
    {
        if (rayLine != null)
            Destroy(rayLine.gameObject);
        if (rayMat != null)
            Destroy(rayMat);
        if (hoverTickClip != null)
            Destroy(hoverTickClip);
        if (selectClickClip != null)
            Destroy(selectClickClip);
    }

    private void OnEnable()
    {
        if (libraryController != null)
        {
            libraryController.OnMemoryChanged += HandleMemoryChanged;
            libraryController.OnLibraryUpdated += HandleLibraryUpdated;
        }
    }

    private void OnDisable()
    {
        if (libraryController != null)
        {
            libraryController.OnMemoryChanged -= HandleMemoryChanged;
            libraryController.OnLibraryUpdated -= HandleLibraryUpdated;
        }
    }

    private void Update()
    {
        if (handSubsystem == null || !handSubsystem.running)
        {
            s_HandSubsystems.Clear();
            SubsystemManager.GetSubsystems(s_HandSubsystems);
            handSubsystem = s_HandSubsystems.Count > 0 ? s_HandSubsystems[0] : null;
        }

        bool usingEditorPreview = Application.isEditor && previewInEditorWithoutXR &&
                                  (handSubsystem == null || !handSubsystem.running);

        if (usingEditorPreview && Keyboard.current != null && Keyboard.current.mKey.wasPressedThisFrame)
            editorMenuVisible = !editorMenuVisible;

        UpdatePalmPlacement(usingEditorPreview);
        UpdateRaySelection(usingEditorPreview);
        UpdateScannerSection();
        UpdateAudioSection();
        UpdateButtonVisuals();
    }

    private void ResolveReferences()
    {
        if (passthroughSetup == null)
            passthroughSetup = FindFirstObjectByType<MixedRealityPassthroughSetup>(FindObjectsInactive.Include);

        if (libraryController == null)
            libraryController = FindFirstObjectByType<MemoryLibraryController>(FindObjectsInactive.Include);

        if (transformController == null)
            transformController = FindFirstObjectByType<MemoryHandTransformController>(FindObjectsInactive.Include);

        if (opacityController == null)
            opacityController = FindFirstObjectByType<MemoryOpacityController>(FindObjectsInactive.Include);

        if (materialisationController == null)
            materialisationController = FindFirstObjectByType<MemoryMaterialisationController>(FindObjectsInactive.Include);

        if (photobookRecognizer == null)
            photobookRecognizer = FindFirstObjectByType<PhotobookPhotoRecognizer>(FindObjectsInactive.Include);

        if (soundController == null)
            soundController = FindFirstObjectByType<LocalizedSoundController>(FindObjectsInactive.Include);

        if (xrOrigin == null)
        {
            if (Camera.main != null && Camera.main.transform.parent != null)
                xrOrigin = Camera.main.transform.parent;
        }
    }

    private void BuildSprites()
    {
        roundedPanelSprite = CreateRoundedRectSprite(128, 28, false, 0f);
        roundedOutlineSprite = CreateRoundedRectSprite(128, 28, true, 2f);
        roundedPillSprite = CreateRoundedRectSprite(96, 20, false, 0f);
        circlePointerSprite = CreateCircleSprite(64);
    }

    private void BuildAppleGlassUI()
    {
        GameObject canvasGo = new GameObject("ApplePalmMenuCanvas");
        canvasGo.transform.SetParent(transform, false);
        canvasGo.transform.localScale = Vector3.one * panelScale;

        menuCanvas = canvasGo.AddComponent<Canvas>();
        menuCanvas.renderMode = RenderMode.WorldSpace;
        menuCanvas.sortingOrder = 50;

        canvasGroup = canvasGo.AddComponent<CanvasGroup>();
        canvasGroup.alpha = 0f;

        rootRect = canvasGo.GetComponent<RectTransform>();
        int memoryCount = libraryController != null ? libraryController.Memories.Count : 0;
        int perPage = Mathf.Max(1, memoriesPerPage);
        int visibleRows = Mathf.Max(1, Mathf.Min(memoryCount, perPage));
        bool needsPagination = memoryCount > perPage;
        float memoryListHeight = visibleRows * 46f + (needsPagination ? 38f : 0f);
        float totalHeight = 398f + memoryListHeight + (soundController != null ? 140f : 0f);
        rootRect.sizeDelta = new Vector2(360f, totalHeight);

        // Outer glass container
        Image bg = canvasGo.AddComponent<Image>();
        bg.sprite = roundedPanelSprite;
        bg.type = Image.Type.Sliced;
        bg.color = ColGlassBg;

        // Subtle specular border
        GameObject borderGo = CreateUIObject("GlassBorder", rootRect);
        LayoutElement borderLe = borderGo.AddComponent<LayoutElement>();
        borderLe.ignoreLayout = true;
        RectTransform borderRect = borderGo.GetComponent<RectTransform>();
        StretchFull(borderRect);
        Image borderImg = borderGo.AddComponent<Image>();
        borderImg.sprite = roundedOutlineSprite;
        borderImg.type = Image.Type.Sliced;
        borderImg.color = ColGlassBorder;

        VerticalLayoutGroup rootLayout = canvasGo.AddComponent<VerticalLayoutGroup>();
        rootLayout.padding = new RectOffset(20, 20, 18, 18);
        rootLayout.spacing = 12f;
        rootLayout.childControlWidth = true;
        rootLayout.childControlHeight = false;
        rootLayout.childForceExpandWidth = true;
        rootLayout.childForceExpandHeight = false;

        // Header row
        BuildHeader(rootRect);

        // Environment section
        BuildSectionLabel(rootRect, "ENVIRONMENT");
        BuildEnvironmentSegment(rootRect);

        // Memories section
        BuildSectionLabel(rootRect, "MEMORIES");
        BuildMemoryList(rootRect);

        // Photo scanner section
        BuildSectionLabel(rootRect, "PHOTO SCANNER");
        BuildScannerSection(rootRect);

        // Audio settings section
        if (soundController != null)
        {
            BuildSectionLabel(rootRect, "AUDIO");
            BuildAudioSection(rootRect);
        }

        // Quick actions footer
        BuildFooterActions(rootRect);

        // Quit action row
        BuildQuitRow(rootRect);

        // Right-hand ray pointer dot (ignoreLayout prevents VerticalLayoutGroup from stretching it horizontally)
        GameObject cursorGo = CreateUIObject("RayPointerDot", rootRect);
        LayoutElement cursorLe = cursorGo.AddComponent<LayoutElement>();
        cursorLe.ignoreLayout = true;
        RectTransform cursorRect = cursorGo.GetComponent<RectTransform>();
        cursorRect.anchorMin = new Vector2(0.5f, 0.5f);
        cursorRect.anchorMax = new Vector2(0.5f, 0.5f);
        cursorRect.pivot = new Vector2(0.5f, 0.5f);
        cursorRect.sizeDelta = new Vector2(18f, 18f);
        cursorImage = cursorGo.AddComponent<Image>();
        cursorImage.sprite = circlePointerSprite;
        cursorImage.type = Image.Type.Simple;
        cursorImage.preserveAspect = true;
        cursorImage.color = Color.white;
        cursorImage.enabled = false;
        cursorTransform = cursorGo.transform;
        cursorTransform.SetAsLastSibling();
    }

    private void BuildHeader(RectTransform parent)
    {
        GameObject row = CreateUIObject("Header", parent);
        RectTransform rowRect = row.GetComponent<RectTransform>();
        rowRect.sizeDelta = new Vector2(0f, 34f);

        HorizontalLayoutGroup h = row.AddComponent<HorizontalLayoutGroup>();
        h.childControlWidth = true;
        h.childControlHeight = true;
        h.childForceExpandWidth = false;
        h.spacing = 8f;

        GameObject titleGo = CreateUIObject("Title", rowRect);
        LayoutElement titleLe = titleGo.AddComponent<LayoutElement>();
        titleLe.flexibleWidth = 1f;
        TextMeshProUGUI titleTmp = titleGo.AddComponent<TextMeshProUGUI>();
        titleTmp.text = "Glimpse of a Memory";
        titleTmp.fontSize = 18f;
        titleTmp.fontStyle = FontStyles.Bold;
        titleTmp.color = ColTextPrimary;
        titleTmp.alignment = TextAlignmentOptions.MidlineLeft;

        // Pin pill button
        PokeButton pinBtn = CreatePillButton(
            "PinButton",
            rowRect,
            "Pin",
            64f,
            30f,
            ColPillIdle,
            ColAccentBlue,
            () => isPinned = !isPinned,
            () => isPinned
        );
        pinBtn.selectedTextColor = ColTextPrimary;
    }

    private void BuildSectionLabel(RectTransform parent, string text)
    {
        GameObject go = CreateUIObject("Section_" + text, parent);
        RectTransform rt = go.GetComponent<RectTransform>();
        rt.sizeDelta = new Vector2(0f, 16f);

        TextMeshProUGUI tmp = go.AddComponent<TextMeshProUGUI>();
        tmp.text = text;
        tmp.fontSize = 11f;
        tmp.characterSpacing = 6f;
        tmp.fontStyle = FontStyles.Bold;
        tmp.color = ColTextSecondary;
        tmp.alignment = TextAlignmentOptions.MidlineLeft;
    }

    private void BuildEnvironmentSegment(RectTransform parent)
    {
        GameObject track = CreateUIObject("EnvironmentSegment", parent);
        RectTransform trackRect = track.GetComponent<RectTransform>();
        trackRect.sizeDelta = new Vector2(0f, 44f);

        Image trackImg = track.AddComponent<Image>();
        trackImg.sprite = roundedPillSprite;
        trackImg.type = Image.Type.Sliced;
        trackImg.color = ColTrackBg;

        HorizontalLayoutGroup h = track.AddComponent<HorizontalLayoutGroup>();
        h.padding = new RectOffset(4, 4, 4, 4);
        h.spacing = 4f;
        h.childControlWidth = true;
        h.childControlHeight = true;
        h.childForceExpandWidth = true;
        h.childForceExpandHeight = true;

        CreateSegmentButton(
            "PassthroughBtn",
            trackRect,
            "Passthrough",
            () => passthroughSetup?.SetEnvironmentMode(MixedRealityPassthroughSetup.EnvironmentMode.Passthrough),
            () => passthroughSetup == null || passthroughSetup.CurrentMode == MixedRealityPassthroughSetup.EnvironmentMode.Passthrough
        );

        CreateSegmentButton(
            "BlackBoxBtn",
            trackRect,
            "Black Box",
            () => passthroughSetup?.SetEnvironmentMode(MixedRealityPassthroughSetup.EnvironmentMode.BlackBox),
            () => passthroughSetup != null && passthroughSetup.CurrentMode == MixedRealityPassthroughSetup.EnvironmentMode.BlackBox
        );
    }

    private void BuildMemoryList(RectTransform parent)
    {
        GameObject listGo = CreateUIObject("MemoryList", parent);
        RectTransform listRect = listGo.GetComponent<RectTransform>();

        VerticalLayoutGroup v = listGo.AddComponent<VerticalLayoutGroup>();
        v.spacing = 6f;
        v.childControlWidth = true;
        v.childControlHeight = false;
        v.childForceExpandWidth = true;
        v.childForceExpandHeight = false;

        if (libraryController == null || libraryController.Memories.Count == 0)
        {
            listRect.sizeDelta = new Vector2(0f, 40f);
            GameObject emptyGo = CreateUIObject("EmptyLabel", listRect);
            emptyGo.GetComponent<RectTransform>().sizeDelta = new Vector2(0f, 38f);
            TextMeshProUGUI emptyTmp = emptyGo.AddComponent<TextMeshProUGUI>();
            emptyTmp.text = "Drop .ply files in Assets/StreamingAssets";
            emptyTmp.fontSize = 13f;
            emptyTmp.color = ColTextSecondary;
            emptyTmp.alignment = TextAlignmentOptions.Center;
            return;
        }

        int totalMemories = libraryController.Memories.Count;
        int perPage = Mathf.Max(1, memoriesPerPage);
        int visibleRows = Mathf.Min(totalMemories, perPage);
        bool needsPagination = totalMemories > perPage;

        listRect.sizeDelta = new Vector2(
            0f,
            visibleRows * 40f + Mathf.Max(0, visibleRows - 1) * 6f + (needsPagination ? 38f : 0f)
        );

        memoryButtons.Clear();
        slotMemoryIndices.Clear();

        for (int i = 0; i < visibleRows; i++)
        {
            int slotIndex = i;
            slotMemoryIndices.Add(-1);
            PokeButton memBtn = CreatePillButton(
                "MemorySlot_" + i,
                listRect,
                string.Empty,
                0f,
                40f,
                ColPillIdle,
                new Color(1f, 1f, 1f, 0.24f),
                () =>
                {
                    int memIdx = slotMemoryIndices[slotIndex];
                    if (memIdx >= 0)
                        libraryController.SelectMemory(memIdx);
                },
                () => slotMemoryIndices[slotIndex] >= 0 && libraryController.ActiveIndex == slotMemoryIndices[slotIndex]
            );
            memBtn.selectedTextColor = ColTextPrimary;
            memBtn.label.alignment = TextAlignmentOptions.MidlineLeft;
            memBtn.label.margin = new Vector4(14f, 0f, 14f, 0f);
            memoryButtons.Add(memBtn);
        }

        if (needsPagination)
            BuildPaginationRow(listRect);

        if (libraryController.ActiveIndex >= 0)
            currentPage = libraryController.ActiveIndex / perPage;

        RefreshMemoryPage();
    }

    private void BuildPaginationRow(RectTransform parent)
    {
        GameObject row = CreateUIObject("PaginationRow", parent);
        RectTransform rowRect = row.GetComponent<RectTransform>();
        rowRect.sizeDelta = new Vector2(0f, 32f);

        HorizontalLayoutGroup h = row.AddComponent<HorizontalLayoutGroup>();
        h.spacing = 8f;
        h.childControlWidth = true;
        h.childControlHeight = true;
        h.childForceExpandWidth = false;
        h.childForceExpandHeight = true;

        CreatePillButton(
            "PrevPageBtn",
            rowRect,
            "<",
            52f,
            32f,
            ColPillIdle,
            ColPillHover,
            () => ChangePage(-1),
            null
        );

        GameObject pageGo = CreateUIObject("PageIndicator", rowRect);
        LayoutElement pageLe = pageGo.AddComponent<LayoutElement>();
        pageLe.flexibleWidth = 1f;
        pageIndicatorLabel = pageGo.AddComponent<TextMeshProUGUI>();
        pageIndicatorLabel.text = "1 / 1";
        pageIndicatorLabel.fontSize = 13f;
        pageIndicatorLabel.fontStyle = FontStyles.Normal;
        pageIndicatorLabel.fontWeight = FontWeight.SemiBold;
        pageIndicatorLabel.color = ColTextSecondary;
        pageIndicatorLabel.alignment = TextAlignmentOptions.Center;

        CreatePillButton(
            "NextPageBtn",
            rowRect,
            ">",
            52f,
            32f,
            ColPillIdle,
            ColPillHover,
            () => ChangePage(1),
            null
        );
    }

    private void ChangePage(int delta)
    {
        if (libraryController == null || libraryController.Memories.Count == 0)
            return;

        int perPage = Mathf.Max(1, memoriesPerPage);
        int pageCount = Mathf.Max(1, Mathf.CeilToInt(libraryController.Memories.Count / (float)perPage));
        currentPage = ((currentPage + delta) % pageCount + pageCount) % pageCount;
        RefreshMemoryPage();
    }

    private void RefreshMemoryPage()
    {
        if (libraryController == null || memoryButtons.Count == 0)
            return;

        int total = libraryController.Memories.Count;
        int perPage = Mathf.Max(1, memoriesPerPage);
        int pageCount = Mathf.Max(1, Mathf.CeilToInt(total / (float)perPage));
        currentPage = Mathf.Clamp(currentPage, 0, pageCount - 1);

        int startIdx = currentPage * perPage;
        for (int i = 0; i < memoryButtons.Count; i++)
        {
            int memIdx = startIdx + i;
            bool hasItem = memIdx < total;
            slotMemoryIndices[i] = hasItem ? memIdx : -1;

            PokeButton btn = memoryButtons[i];
            btn.rect.gameObject.SetActive(hasItem);
            if (hasItem)
                btn.label.text = libraryController.Memories[memIdx].displayName;
        }

        if (pageIndicatorLabel != null)
            pageIndicatorLabel.text = $"{currentPage + 1} / {pageCount}";
    }

    private void BuildFooterActions(RectTransform parent)
    {
        GameObject row = CreateUIObject("FooterActions", parent);
        RectTransform rowRect = row.GetComponent<RectTransform>();
        rowRect.sizeDelta = new Vector2(0f, 38f);

        HorizontalLayoutGroup h = row.AddComponent<HorizontalLayoutGroup>();
        h.spacing = 8f;
        h.childControlWidth = true;
        h.childControlHeight = true;
        h.childForceExpandWidth = true;
        h.childForceExpandHeight = true;

        CreatePillButton(
            "ReplayBtn",
            rowRect,
            "Replay Reveal",
            0f,
            36f,
            ColPillIdle,
            ColPillSelected,
            () =>
            {
                opacityController?.RestoreMemory();
                materialisationController?.RestartMaterialisation();
            },
            null
        );

        CreatePillButton(
            "ResetPoseBtn",
            rowRect,
            "Reset Pose",
            0f,
            36f,
            ColPillIdle,
            ColPillSelected,
            () => transformController?.ResetTransform(),
            null
        );
    }

    private void BuildQuitRow(RectTransform parent)
    {
        GameObject rowObj = new GameObject("QuitRow", typeof(RectTransform));
        rowObj.transform.SetParent(parent, false);
        RectTransform rowRect = rowObj.GetComponent<RectTransform>();
        rowRect.sizeDelta = new Vector2(328f, 34f);

        HorizontalLayoutGroup rowLayout = rowObj.AddComponent<HorizontalLayoutGroup>();
        rowLayout.childControlWidth = true;
        rowLayout.childControlHeight = true;
        rowLayout.childForceExpandWidth = true;
        rowLayout.childForceExpandHeight = true;

        PokeButton quitBtn = CreatePillButton(
            "QuitAppBtn",
            rowRect,
            "Quit App",
            0f,
            34f,
            ColQuitIdle,
            ColPillSelected,
            QuitApplication,
            null
        );
        if (quitBtn != null)
            quitBtn.hoverColor = ColQuitHover;
    }

    private static void QuitApplication()
    {
#if UNITY_EDITOR
        UnityEditor.EditorApplication.isPlaying = false;
#else
        Application.Quit();
#endif
    }

    private void BuildAudioSection(RectTransform parent)
    {
        // Row 1: Sound on/off + volume stepper
        GameObject row = CreateUIObject("AudioVolumeRow", parent);
        RectTransform rowRect = row.GetComponent<RectTransform>();
        rowRect.sizeDelta = new Vector2(0f, 38f);

        HorizontalLayoutGroup h = row.AddComponent<HorizontalLayoutGroup>();
        h.spacing = 8f;
        h.childControlWidth = true;
        h.childControlHeight = true;
        h.childForceExpandWidth = false;
        h.childForceExpandHeight = true;

        soundToggleButton = CreatePillButton(
            "SoundToggleBtn",
            rowRect,
            "Sound: ON",
            118f,
            36f,
            ColPillIdle,
            ColAccentBlue,
            () => { if (soundController != null) soundController.Muted = !soundController.Muted; },
            () => soundController != null && !soundController.Muted
        );
        soundToggleButton.selectedTextColor = ColTextPrimary;

        CreatePillButton("VolumeDownBtn", rowRect, "-", 48f, 36f, ColPillIdle, ColPillHover,
            () => StepVolume(-0.1f), null);

        GameObject valueGo = CreateUIObject("VolumeValue", rowRect);
        LayoutElement valueLe = valueGo.AddComponent<LayoutElement>();
        valueLe.flexibleWidth = 1f;
        volumeValueLabel = valueGo.AddComponent<TextMeshProUGUI>();
        volumeValueLabel.text = "Volume 90%";
        volumeValueLabel.fontSize = 13f;
        volumeValueLabel.fontWeight = FontWeight.SemiBold;
        volumeValueLabel.color = ColTextPrimary;
        volumeValueLabel.alignment = TextAlignmentOptions.Center;

        CreatePillButton("VolumeUpBtn", rowRect, "+", 48f, 36f, ColPillIdle, ColPillHover,
            () => StepVolume(0.1f), null);

        // Row 2: Soundscape liveliness (how often details like birds, voices, gulls happen)
        GameObject track = CreateUIObject("AudioDetailSegment", parent);
        RectTransform trackRect = track.GetComponent<RectTransform>();
        trackRect.sizeDelta = new Vector2(0f, 44f);

        Image trackImg = track.AddComponent<Image>();
        trackImg.sprite = roundedPillSprite;
        trackImg.type = Image.Type.Sliced;
        trackImg.color = ColTrackBg;

        HorizontalLayoutGroup seg = track.AddComponent<HorizontalLayoutGroup>();
        seg.padding = new RectOffset(4, 4, 4, 4);
        seg.spacing = 4f;
        seg.childControlWidth = true;
        seg.childControlHeight = true;
        seg.childForceExpandWidth = true;
        seg.childForceExpandHeight = true;

        CreateSegmentButton("AudioCalmBtn", trackRect, "Calm",
            () => SetSoundscapePreset(0.4f, 0.8f),
            () => soundController != null && soundController.DetailDensity < 0.7f);
        CreateSegmentButton("AudioNaturalBtn", trackRect, "Natural",
            () => SetSoundscapePreset(1f, 1f),
            () => soundController != null && soundController.DetailDensity >= 0.7f && soundController.DetailDensity < 1.4f);
        CreateSegmentButton("AudioLivelyBtn", trackRect, "Lively",
            () => SetSoundscapePreset(1.8f, 1.15f),
            () => soundController != null && soundController.DetailDensity >= 1.4f);
    }

    private void StepVolume(float delta)
    {
        if (soundController == null)
            return;
        soundController.MasterVolume = Mathf.Round((soundController.MasterVolume + delta) * 10f) / 10f;
        if (delta > 0f && soundController.Muted)
            soundController.Muted = false;
    }

    private void SetSoundscapePreset(float density, float bedLevel)
    {
        if (soundController == null)
            return;
        soundController.DetailDensity = density;
        soundController.BedLevel = bedLevel;
    }

    private void UpdateAudioSection()
    {
        if (soundController == null)
            return;

        if (soundToggleButton != null)
            soundToggleButton.label.text = soundController.Muted ? "Sound: OFF" : "Sound: ON";

        if (volumeValueLabel != null)
        {
            int pct = Mathf.RoundToInt(soundController.MasterVolume * 100f);
            volumeValueLabel.text = soundController.Muted ? $"Muted ({pct}%)" : $"Volume {pct}%";
        }
    }

    private void BuildScannerSection(RectTransform parent)
    {
        GameObject container = CreateUIObject("ScannerSection", parent);
        RectTransform containerRect = container.GetComponent<RectTransform>();
        containerRect.sizeDelta = new Vector2(0f, 62f);

        VerticalLayoutGroup v = container.AddComponent<VerticalLayoutGroup>();
        v.spacing = 6f;
        v.childControlWidth = true;
        v.childControlHeight = false;
        v.childForceExpandWidth = true;
        v.childForceExpandHeight = false;

        scannerActionButton = CreatePillButton(
            "ScannerActionBtn",
            containerRect,
            "Start Photo Scan",
            0f,
            36f,
            ColPillIdle,
            ColAccentBlue,
            HandleScannerButtonClicked,
            () => (libraryController == null || !libraryController.IsMemoryVisible) &&
                  photobookRecognizer != null &&
                  !photobookRecognizer.IsInitializing &&
                  photobookRecognizer.HasCameraPermission &&
                  photobookRecognizer.IsUserScanEnabled
        );
        scannerActionButton.selectedTextColor = ColTextPrimary;

        GameObject statusGo = CreateUIObject("ScannerStatus", containerRect);
        statusGo.GetComponent<RectTransform>().sizeDelta = new Vector2(0f, 18f);
        scannerStatusLabel = statusGo.AddComponent<TextMeshProUGUI>();
        scannerStatusLabel.text = "Scanner idle · Tap to start";
        scannerStatusLabel.fontSize = 11f;
        scannerStatusLabel.color = ColTextSecondary;
        scannerStatusLabel.alignment = TextAlignmentOptions.MidlineLeft;
        scannerStatusLabel.overflowMode = TextOverflowModes.Ellipsis;
        scannerStatusLabel.textWrappingMode = TextWrappingModes.NoWrap;
    }

    private void HandleScannerButtonClicked()
    {
        if (photobookRecognizer == null)
            photobookRecognizer = FindFirstObjectByType<PhotobookPhotoRecognizer>(FindObjectsInactive.Include);

        if (libraryController != null && libraryController.IsMemoryVisible)
        {
            libraryController.CloseMemory();
            photobookRecognizer?.SetScanningEnabled(true);
            return;
        }

        if (photobookRecognizer == null || photobookRecognizer.IsInitializing)
            return;

        if (!photobookRecognizer.IsUserScanEnabled)
        {
            photobookRecognizer.SetScanningEnabled(true);
            return;
        }

        if (!photobookRecognizer.HasCameraPermission)
        {
            photobookRecognizer.RetryCameraPermission();
            return;
        }

        photobookRecognizer.SetScanningEnabled(false);
    }

    private void UpdateScannerSection()
    {
        if (scannerActionButton == null && scannerStatusLabel == null)
            return;

        if (photobookRecognizer == null)
            photobookRecognizer = FindFirstObjectByType<PhotobookPhotoRecognizer>(FindObjectsInactive.Include);

        if (scannerActionButton != null)
        {
            if (libraryController != null && libraryController.IsMemoryVisible)
                scannerActionButton.label.text = "Close & Scan Photos";
            else if (photobookRecognizer != null && photobookRecognizer.IsInitializing)
                scannerActionButton.label.text = "Starting Scanner…";
            else if (photobookRecognizer == null || !photobookRecognizer.IsUserScanEnabled)
                scannerActionButton.label.text = "Start Photo Scan";
            else if (!photobookRecognizer.HasCameraPermission)
                scannerActionButton.label.text = "Allow Camera Access";
            else
                scannerActionButton.label.text = "Scan Photos: ON";
        }

        if (scannerStatusLabel != null)
        {
            scannerStatusLabel.text = photobookRecognizer != null
                ? photobookRecognizer.DiagnosticStatus
                : "Recognizer inactive";
        }
    }

    private PokeButton CreateSegmentButton(string name, RectTransform parent, string label, Action onClick, Func<bool> isSelected)
    {
        return CreatePillButton(name, parent, label, 0f, 0f, new Color(1f, 1f, 1f, 0.02f), ColPillSelected, onClick, isSelected);
    }

    private PokeButton CreatePillButton(
        string name,
        RectTransform parent,
        string text,
        float width,
        float height,
        Color baseColor,
        Color selectedColor,
        Action onClick,
        Func<bool> isSelected)
    {
        GameObject go = CreateUIObject(name, parent);
        RectTransform rt = go.GetComponent<RectTransform>();
        if (width > 0f || height > 0f)
            rt.sizeDelta = new Vector2(width, height);

        if (width > 0f)
        {
            LayoutElement le = go.AddComponent<LayoutElement>();
            le.preferredWidth = width;
        }

        Image img = go.AddComponent<Image>();
        img.sprite = roundedPillSprite;
        img.type = Image.Type.Sliced;
        img.color = baseColor;

        GameObject txtGo = CreateUIObject("Label", rt);
        StretchFull(txtGo.GetComponent<RectTransform>());
        TextMeshProUGUI tmp = txtGo.AddComponent<TextMeshProUGUI>();
        tmp.text = text;
        tmp.fontSize = 14f;
        tmp.fontStyle = FontStyles.Normal;
        tmp.fontWeight = FontWeight.SemiBold;
        tmp.color = ColTextPrimary;
        tmp.alignment = TextAlignmentOptions.Center;

        PokeButton btn = new PokeButton
        {
            rect = rt,
            background = img,
            label = tmp,
            onClick = onClick,
            isSelected = isSelected,
            baseColor = baseColor,
            selectedColor = selectedColor,
            hoverColor = ColPillHover,
            baseTextColor = ColTextPrimary,
            selectedTextColor = ColTextDark
        };

        buttons.Add(btn);
        return btn;
    }

    private void UpdatePalmPlacement(bool usingEditorPreview)
    {
        bool shouldShow = isPinned;

        if (usingEditorPreview)
        {
            shouldShow = isPinned || editorMenuVisible;
            if (shouldShow && !isPinned && Camera.main != null)
            {
                Vector3 targetPos = Camera.main.transform.TransformPoint(editorCameraOffset);
                Vector3 toPanel = (targetPos - Camera.main.transform.position).normalized;
                Quaternion targetRot = Quaternion.LookRotation(toPanel, Camera.main.transform.up);

                float t = 1f - Mathf.Exp(-followSmoothness * Time.deltaTime);
                if (menuCanvas.transform.position == Vector3.zero)
                {
                    menuCanvas.transform.SetPositionAndRotation(targetPos, targetRot);
                }
                else
                {
                    menuCanvas.transform.position = Vector3.Lerp(menuCanvas.transform.position, targetPos, t);
                    menuCanvas.transform.rotation = Quaternion.Slerp(menuCanvas.transform.rotation, targetRot, t);
                }
            }
            else if (isPinned && Camera.main != null)
            {
                Vector3 toPanel = (menuCanvas.transform.position - Camera.main.transform.position).normalized;
                if (toPanel.sqrMagnitude > 0.001f)
                {
                    Quaternion targetRot = Quaternion.LookRotation(toPanel, Vector3.up);
                    menuCanvas.transform.rotation = Quaternion.Slerp(
                        menuCanvas.transform.rotation,
                        targetRot,
                        1f - Mathf.Exp(-8f * Time.deltaTime)
                    );
                }
            }
        }
        else if (!isPinned && handSubsystem != null && handSubsystem.running && handSubsystem.leftHand.isTracked)
        {
            XRHandJoint palm = handSubsystem.leftHand.GetJoint(XRHandJointID.Palm);
            if (palm.TryGetPose(out Pose palmPose) && Camera.main != null)
            {
                Vector3 palmWorld = ToWorldPos(palmPose.position);
                Quaternion palmRot = ToWorldRot(palmPose.rotation);
                Vector3 palmNormal = -(palmRot * Vector3.up);
                Vector3 toHead = (Camera.main.transform.position - palmWorld).normalized;

                bool facingHead = Vector3.Dot(palmNormal, toHead) >= palmFacingThreshold;
                if (facingHead)
                    palmGraceTimer = palmGraceDuration;
                else
                    palmGraceTimer = Mathf.Max(0f, palmGraceTimer - Time.deltaTime);

                if (facingHead || palmGraceTimer > 0f)
                {
                    shouldShow = true;
                    Vector3 targetPos = palmWorld + Vector3.up * palmOffset.y + toHead * palmOffset.z;
                    Quaternion targetRot = Quaternion.LookRotation((targetPos - Camera.main.transform.position).normalized, Vector3.up);

                    if (!menuPlacedOnce || currentAlpha < 0.02f)
                    {
                        menuCanvas.transform.SetPositionAndRotation(targetPos, targetRot);
                        menuPlacedOnce = true;
                    }
                    else
                    {
                        float t = 1f - Mathf.Exp(-followSmoothness * Time.deltaTime);
                        menuCanvas.transform.position = Vector3.Lerp(menuCanvas.transform.position, targetPos, t);
                        menuCanvas.transform.rotation = Quaternion.Slerp(menuCanvas.transform.rotation, targetRot, t);
                    }
                }
            }
        }
        else if (isPinned && Camera.main != null)
        {
            Vector3 toPanel = (menuCanvas.transform.position - Camera.main.transform.position).normalized;
            if (toPanel.sqrMagnitude > 0.001f)
            {
                Quaternion targetRot = Quaternion.LookRotation(toPanel, Vector3.up);
                menuCanvas.transform.rotation = Quaternion.Slerp(
                    menuCanvas.transform.rotation,
                    targetRot,
                    1f - Mathf.Exp(-8f * Time.deltaTime)
                );
            }
        }

        float targetAlpha = shouldShow ? 1f : 0f;
        currentAlpha = Mathf.Lerp(currentAlpha, targetAlpha, 1f - Mathf.Exp(-fadeSpeed * Time.deltaTime));
        canvasGroup.alpha = currentAlpha;
        menuCanvas.gameObject.SetActive(currentAlpha > 0.01f || shouldShow);
    }

    private void UpdateRaySelection(bool usingEditorPreview)
    {
        if (usingEditorPreview)
        {
            SetRayVisible(false, Vector3.zero, Vector3.zero, false);
            if (currentAlpha < 0.5f || Camera.main == null || Mouse.current == null)
            {
                HideCursorAndClearHover();
                return;
            }

            Ray mouseRay = Camera.main.ScreenPointToRay(Mouse.current.position.ReadValue());
            if (!TryIntersectPanelPlane(mouseRay, 10f, out Vector3 hitWorld))
            {
                HideCursorAndClearHover();
                return;
            }

            Vector3 hitLocal = rootRect.InverseTransformPoint(hitWorld);
            bool insidePanel = GetPaddedPanelRect(20f).Contains(new Vector2(hitLocal.x, hitLocal.y));
            IsInteractingWithMenu = insidePanel;

            UpdateCursorVisual(insidePanel, hitLocal);
            if (!insidePanel)
            {
                hoveredButton = null;
                return;
            }

            bool clicked = Mouse.current.leftButton.wasPressedThisFrame && (Time.time - lastTapTime >= tapCooldown);
            ProcessButtonHit(hitWorld, false, clicked);
            return;
        }

        if (currentAlpha < 0.5f || handSubsystem == null || !handSubsystem.running)
        {
            SetRayVisible(false, Vector3.zero, Vector3.zero, false);
            HideCursorAndClearHover();
            wasPinching = false;
            rayInitialized = false;
            return;
        }

        if (!TryGetRightHandRay(out Vector3 rawOrigin, out Vector3 rawDir, out bool pinchingNow))
        {
            SetRayVisible(false, Vector3.zero, Vector3.zero, false);
            HideCursorAndClearHover();
            wasPinching = false;
            rayInitialized = false;
            return;
        }

        if (!rayInitialized)
        {
            smoothedRayOrigin = rawOrigin;
            smoothedRayDir = rawDir;
            rayInitialized = true;
        }
        else
        {
            float dt = 1f - Mathf.Exp(-raySmoothing * Time.deltaTime);
            smoothedRayOrigin = Vector3.Lerp(smoothedRayOrigin, rawOrigin, dt);
            smoothedRayDir = Vector3.Slerp(smoothedRayDir, rawDir, dt).normalized;
        }

        Ray handRay = new Ray(smoothedRayOrigin, smoothedRayDir);
        if (!TryIntersectPanelPlane(handRay, maxRayDistance, out Vector3 rayHitWorld))
        {
            SetRayVisible(false, Vector3.zero, Vector3.zero, false);
            HideCursorAndClearHover();
            wasPinching = pinchingNow;
            return;
        }

        Vector3 rayHitLocal = rootRect.InverseTransformPoint(rayHitWorld);
        bool inside = GetPaddedPanelRect(36f).Contains(new Vector2(rayHitLocal.x, rayHitLocal.y));
        IsInteractingWithMenu = inside;

        if (!inside)
        {
            SetRayVisible(false, Vector3.zero, Vector3.zero, false);
            if (cursorImage != null)
                cursorImage.enabled = false;
            hoveredButton = null;
            wasPinching = pinchingNow;
            return;
        }

        bool triggeredThisFrame = pinchingNow && !wasPinching && (Time.time - lastTapTime >= tapCooldown);
        bool hoveringAnyButton = ProcessButtonHit(rayHitWorld, pinchingNow, triggeredThisFrame);

        SetRayVisible(true, smoothedRayOrigin, rayHitWorld, hoveringAnyButton);
        UpdateCursorVisual(true, rayHitLocal);

        wasPinching = pinchingNow;
    }

    private bool TryGetRightHandRay(out Vector3 origin, out Vector3 direction, out bool isPinching)
    {
        MetaAimHand rightAim = MetaAimHand.right;
        if (rightAim != null)
        {
            MetaAimFlags flags = (MetaAimFlags)(uint)rightAim.aimFlags.ReadValue();
            if ((flags & (MetaAimFlags.Valid | MetaAimFlags.Computed)) != 0)
            {
                Vector3 aimDir = ToWorldRot(rightAim.deviceRotation.ReadValue()) * Vector3.forward;
                if (aimDir.sqrMagnitude > 0.01f)
                {
                    origin = ToWorldPos(rightAim.devicePosition.ReadValue());
                    direction = aimDir.normalized;
                    isPinching = rightAim.indexPressed.isPressed;
                    wasRayPinching = isPinching;
                    return true;
                }
            }
        }

        XRHand rightHand = handSubsystem.rightHand;
        if (!rightHand.isTracked)
        {
            origin = Vector3.zero;
            direction = Vector3.forward;
            isPinching = false;
            wasRayPinching = false;
            return false;
        }

        XRHandJoint indexTip = rightHand.GetJoint(XRHandJointID.IndexTip);
        XRHandJoint indexProximal = rightHand.GetJoint(XRHandJointID.IndexProximal);
        XRHandJoint thumbTip = rightHand.GetJoint(XRHandJointID.ThumbTip);
        XRHandJoint palm = rightHand.GetJoint(XRHandJointID.Palm);

        if (!indexTip.TryGetPose(out Pose tipPose))
        {
            origin = Vector3.zero;
            direction = Vector3.forward;
            isPinching = false;
            wasRayPinching = false;
            return false;
        }

        Vector3 tipWorld = ToWorldPos(tipPose.position);
        Vector3 baseWorld = tipWorld;
        if (indexProximal.TryGetPose(out Pose proxPose))
            baseWorld = ToWorldPos(proxPose.position);
        else if (palm.TryGetPose(out Pose palmPose))
            baseWorld = ToWorldPos(palmPose.position);

        Vector3 dir = tipWorld - baseWorld;
        direction = dir.sqrMagnitude > 0.00001f ? dir.normalized : Camera.main.transform.forward;
        origin = tipWorld;

        if (thumbTip.TryGetPose(out Pose thumbPose))
        {
            float pinchDist = Vector3.Distance(ToWorldPos(thumbPose.position), tipWorld);
            wasRayPinching = wasRayPinching
                ? pinchDist <= pinchReleaseDistance
                : pinchDist <= pinchStartDistance;
        }
        else
        {
            wasRayPinching = false;
        }

        isPinching = wasRayPinching;
        return true;
    }

    private bool ProcessButtonHit(Vector3 hitWorld, bool holdingPinch, bool triggeredThisFrame)
    {
        PokeButton newHover = null;
        for (int i = 0; i < buttons.Count; i++)
        {
            PokeButton btn = buttons[i];
            if (!btn.rect.gameObject.activeInHierarchy)
                continue;

            Vector3 localInBtn = btn.rect.InverseTransformPoint(hitWorld);
            if (btn.rect.rect.Contains(new Vector2(localInBtn.x, localInBtn.y)))
            {
                newHover = btn;
                if (!holdingPinch)
                    btn.pressAnim = Mathf.Max(btn.pressAnim, 0.3f);

                if (triggeredThisFrame)
                {
                    btn.pressAnim = 1f;
                    cursorPulseAnim = 1f;
                    lastTapTime = Time.time;
                    TriggerFeedback(true, hitWorld);
                    btn.onClick?.Invoke();
                }
                break;
            }
        }

        if (newHover != null && newHover != hoveredButton)
            TriggerFeedback(false, hitWorld);

        hoveredButton = newHover;
        return newHover != null;
    }

    private bool TryIntersectPanelPlane(Ray ray, float maxDistance, out Vector3 hitWorld)
    {
        hitWorld = Vector3.zero;
        float denom = Vector3.Dot(rootRect.forward, ray.direction);
        if (Mathf.Abs(denom) < 0.0001f)
            return false;

        float enter = Vector3.Dot(rootRect.position - ray.origin, rootRect.forward) / denom;
        if (enter <= 0f || enter > maxDistance)
            return false;

        hitWorld = ray.GetPoint(enter);
        return true;
    }

    private Rect GetPaddedPanelRect(float padding)
    {
        Rect r = rootRect.rect;
        r.xMin -= padding;
        r.xMax += padding;
        r.yMin -= padding;
        r.yMax += padding;
        return r;
    }

    private void HideCursorAndClearHover()
    {
        IsInteractingWithMenu = false;
        hoveredButton = null;
        if (cursorImage != null)
            cursorImage.enabled = false;
    }

    private void UpdateCursorVisual(bool visible, Vector3 hitLocal)
    {
        if (cursorImage == null)
            return;

        cursorImage.enabled = visible;
        if (visible)
        {
            cursorTransform.localPosition = new Vector3(hitLocal.x, hitLocal.y, -2f);
            float scale = 1f + cursorPulseAnim * 0.45f;
            cursorTransform.localScale = Vector3.one * scale;
        }
        cursorPulseAnim = Mathf.MoveTowards(cursorPulseAnim, 0f, Time.deltaTime * 6f);
    }

    private void BuildRayVisuals()
    {
        Shader shader = Shader.Find("Sprites/Default");
        if (shader == null)
            shader = Shader.Find("Universal Render Pipeline/Unlit");
        if (shader == null)
            return;

        GameObject rayGo = new GameObject("RightHandMenuRay");
        rayLine = rayGo.AddComponent<LineRenderer>();
        rayLine.useWorldSpace = true;
        rayLine.positionCount = 2;
        rayLine.startWidth = 0.0024f;
        rayLine.endWidth = 0.0008f;
        rayLine.numCapVertices = 4;
        rayLine.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        rayLine.receiveShadows = false;
        rayMat = new Material(shader);
        rayMat.color = rayColorIdle;
        rayLine.material = rayMat;
        rayLine.enabled = false;
    }

    private void SetRayVisible(bool visible, Vector3 start, Vector3 end, bool hoveringButton)
    {
        if (rayLine == null)
            return;

        bool shouldShow = visible && showRayBeam;
        rayLine.enabled = shouldShow;
        if (!shouldShow)
            return;

        rayLine.SetPosition(0, start);
        rayLine.SetPosition(1, end);
        if (rayMat != null)
            rayMat.color = hoveringButton ? rayColorHover : rayColorIdle;
    }

    private void BuildFeedbackAudio()
    {
        GameObject audioGo = new GameObject("MenuTactileAudio");
        audioGo.transform.SetParent(transform, false);
        feedbackAudioSource = audioGo.AddComponent<AudioSource>();
        feedbackAudioSource.playOnAwake = false;
        feedbackAudioSource.spatialBlend = 0.85f;

        hoverTickClip = CreateTactileClip("MenuHoverTick", 0.014f, 1400f, 0f, 180f);
        selectClickClip = CreateTactileClip("MenuSelectClick", 0.024f, 920f, 1840f, 140f);
    }

    private static AudioClip CreateTactileClip(string name, float durationSec, float freqA, float freqB, float decay)
    {
        const int sampleRate = 44100;
        int sampleCount = Mathf.Max(1, Mathf.RoundToInt(durationSec * sampleRate));
        float[] samples = new float[sampleCount];

        for (int i = 0; i < sampleCount; i++)
        {
            float t = i / (float)sampleRate;
            float env = Mathf.Exp(-decay * t);
            float wave = Mathf.Sin(2f * Mathf.PI * freqA * t);
            if (freqB > 0f)
                wave = wave * 0.72f + Mathf.Sin(2f * Mathf.PI * freqB * t) * 0.28f;
            samples[i] = wave * env * 0.6f;
        }

        AudioClip clip = AudioClip.Create(name, sampleCount, 1, sampleRate, false);
        clip.SetData(samples, 0);
        return clip;
    }

    private void TriggerFeedback(bool isSelection, Vector3 worldPos)
    {
        if (enableHaptics)
        {
            float amp = isSelection ? selectHapticAmplitude : hoverHapticAmplitude;
            float dur = isSelection ? selectHapticDuration : hoverHapticDuration;
            SendXRImpulse(UnityEngine.XR.XRNode.RightHand, amp, dur);
            if (isSelection)
                SendXRImpulse(UnityEngine.XR.XRNode.LeftHand, amp * 0.55f, dur);
        }

        if (enableTactileClickAudio && feedbackAudioSource != null)
        {
            AudioClip clip = isSelection ? selectClickClip : hoverTickClip;
            if (clip != null)
            {
                feedbackAudioSource.transform.position = worldPos;
                feedbackAudioSource.PlayOneShot(clip, clickAudioVolume * (isSelection ? 1f : 0.45f));
            }
        }
    }

    private static void SendXRImpulse(UnityEngine.XR.XRNode node, float amplitude, float duration)
    {
        UnityEngine.XR.InputDevice device = UnityEngine.XR.InputDevices.GetDeviceAtXRNode(node);
        if (device.isValid &&
            device.TryGetHapticCapabilities(out UnityEngine.XR.HapticCapabilities caps) &&
            caps.supportsImpulse)
        {
            device.SendHapticImpulse(0u, Mathf.Clamp01(amplitude), Mathf.Max(0.005f, duration));
        }
    }

    private void UpdateButtonVisuals()
    {
        for (int i = 0; i < buttons.Count; i++)
        {
            PokeButton btn = buttons[i];
            if (!btn.rect.gameObject.activeInHierarchy)
                continue;
            bool selected = btn.isSelected != null && btn.isSelected();

            Color targetBg = selected ? btn.selectedColor : (btn.pressAnim > 0.05f ? btn.hoverColor : btn.baseColor);
            Color targetTxt = selected ? btn.selectedTextColor : btn.baseTextColor;

            btn.background.color = Color.Lerp(btn.background.color, targetBg, Time.deltaTime * 14f);
            btn.label.color = Color.Lerp(btn.label.color, targetTxt, Time.deltaTime * 14f);

            float scale = 1f - btn.pressAnim * 0.06f;
            btn.rect.localScale = Vector3.one * scale;
            btn.pressAnim = Mathf.MoveTowards(btn.pressAnim, 0f, Time.deltaTime * 5f);
        }
    }

    private void HandleMemoryChanged(int _)
    {
        // Visual state updates automatically in UpdateButtonVisuals via isSelected()
    }

    private void HandleLibraryUpdated()
    {
        RefreshMemoryPage();
    }

    private Vector3 ToWorldPos(Vector3 localPos)
    {
        return xrOrigin != null ? xrOrigin.TransformPoint(localPos) : localPos;
    }

    private Quaternion ToWorldRot(Quaternion localRot)
    {
        return xrOrigin != null ? xrOrigin.rotation * localRot : localRot;
    }

    private static GameObject CreateUIObject(string name, RectTransform parent)
    {
        GameObject go = new GameObject(name, typeof(RectTransform));
        go.transform.SetParent(parent, false);
        return go;
    }

    private static void StretchFull(RectTransform rt)
    {
        rt.anchorMin = Vector2.zero;
        rt.anchorMax = Vector2.one;
        rt.offsetMin = Vector2.zero;
        rt.offsetMax = Vector2.zero;
    }

    private static Sprite CreateRoundedRectSprite(int size, int radius, bool outlineOnly, float borderWidth)
    {
        Texture2D tex = new Texture2D(size, size, TextureFormat.RGBA32, false);
        tex.wrapMode = TextureWrapMode.Clamp;
        Color[] pixels = new Color[size * size];

        float r = radius;
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                float dx = Mathf.Max(0f, Mathf.Abs(x - (size - 1) * 0.5f) - ((size - 1) * 0.5f - r));
                float dy = Mathf.Max(0f, Mathf.Abs(y - (size - 1) * 0.5f) - ((size - 1) * 0.5f - r));
                float dist = Mathf.Sqrt(dx * dx + dy * dy) - r;

                float outerAlpha = Mathf.Clamp01(0.5f - dist);
                float alpha = outerAlpha;
                if (outlineOnly)
                {
                    float innerAlpha = Mathf.Clamp01(0.5f - (dist + borderWidth));
                    alpha = Mathf.Clamp01(outerAlpha - innerAlpha);
                }

                pixels[y * size + x] = new Color(1f, 1f, 1f, alpha);
            }
        }

        tex.SetPixels(pixels);
        tex.Apply();
        Vector4 border = new Vector4(radius, radius, radius, radius);
        return Sprite.Create(tex, new Rect(0, 0, size, size), new Vector2(0.5f, 0.5f), 100f, 0, SpriteMeshType.FullRect, border);
    }

    private static Sprite CreateCircleSprite(int size)
    {
        Texture2D tex = new Texture2D(size, size, TextureFormat.RGBA32, false);
        tex.wrapMode = TextureWrapMode.Clamp;
        Color[] pixels = new Color[size * size];

        float center = (size - 1) * 0.5f;
        float outerRadius = center - 1.5f;
        float innerRadius = outerRadius - 3.2f;
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                float dx = x - center;
                float dy = y - center;
                float d = Mathf.Sqrt(dx * dx + dy * dy);
                float outerAlpha = Mathf.Clamp01(0.5f - (d - outerRadius));
                float ringFactor = Mathf.Clamp01(0.5f + (d - innerRadius));

                // Soft dark-gray translucent center with crisp light border ring (matches Meta Quest pointer dot)
                Color fillCol = new Color(0.20f, 0.22f, 0.25f, 0.65f);
                Color ringCol = new Color(0.95f, 0.96f, 0.98f, 0.92f);
                Color c = Color.Lerp(fillCol, ringCol, ringFactor);
                c.a *= outerAlpha;
                pixels[y * size + x] = c;
            }
        }

        tex.SetPixels(pixels);
        tex.Apply();
        return Sprite.Create(tex, new Rect(0, 0, size, size), new Vector2(0.5f, 0.5f), 100f);
    }
}
