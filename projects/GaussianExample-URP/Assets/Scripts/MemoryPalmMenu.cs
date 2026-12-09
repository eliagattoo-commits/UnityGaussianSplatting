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
    [SerializeField] private Transform xrOrigin;

    [Header("Palm Placement & Visibility")]
    [SerializeField] private Vector3 palmOffset = new Vector3(0f, 0.095f, 0.03f);
    [SerializeField] private float panelScale = 0.00055f;
    [SerializeField, Range(0f, 1f)] private float palmFacingThreshold = 0.35f;
    [SerializeField] private float followSmoothness = 14f;
    [SerializeField] private float fadeSpeed = 10f;

    [Header("Index-Tip Poke Interaction")]
    [SerializeField] private float hoverDepth = 0.055f;
    [SerializeField] private float pokeDepth = 0.022f;
    [SerializeField] private float tapCooldown = 0.35f;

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
    private int currentPage;

    private Sprite roundedPanelSprite;
    private Sprite roundedOutlineSprite;
    private Sprite roundedPillSprite;
    private bool isPinned;
    private float currentAlpha;
    private float lastTapTime;
    private bool wasPoking;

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

    private void Awake()
    {
        ResolveReferences();
        libraryController?.RefreshFromStreamingAssets();
        BuildSprites();
        BuildAppleGlassUI();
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
        UpdateIndexPoke(usingEditorPreview);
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
        float totalHeight = 250f + memoryListHeight;
        rootRect.sizeDelta = new Vector2(360f, totalHeight);

        // Outer glass container
        Image bg = canvasGo.AddComponent<Image>();
        bg.sprite = roundedPanelSprite;
        bg.type = Image.Type.Sliced;
        bg.color = ColGlassBg;

        // Subtle specular border
        GameObject borderGo = CreateUIObject("GlassBorder", rootRect);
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

        // Quick actions footer
        BuildFooterActions(rootRect);

        // Right-hand fingertip cursor
        GameObject cursorGo = new GameObject("IndexPokeCursor");
        cursorGo.transform.SetParent(rootRect, false);
        RectTransform cursorRect = cursorGo.AddComponent<RectTransform>();
        cursorRect.sizeDelta = new Vector2(18f, 18f);
        cursorImage = cursorGo.AddComponent<Image>();
        cursorImage.sprite = roundedPillSprite;
        cursorImage.color = new Color(1f, 1f, 1f, 0.9f);
        cursorImage.enabled = false;
        cursorTransform = cursorGo.transform;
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

                if (Vector3.Dot(palmNormal, toHead) >= palmFacingThreshold)
                {
                    shouldShow = true;
                    Vector3 targetPos = palmWorld + Vector3.up * palmOffset.y + toHead * palmOffset.z;
                    Quaternion targetRot = Quaternion.LookRotation((targetPos - Camera.main.transform.position).normalized, Vector3.up);

                    float t = 1f - Mathf.Exp(-followSmoothness * Time.deltaTime);
                    menuCanvas.transform.position = Vector3.Lerp(menuCanvas.transform.position, targetPos, t);
                    menuCanvas.transform.rotation = Quaternion.Slerp(menuCanvas.transform.rotation, targetRot, t);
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

    private void UpdateIndexPoke(bool usingEditorPreview)
    {
        if (usingEditorPreview)
        {
            if (currentAlpha < 0.5f || Camera.main == null || Mouse.current == null)
            {
                if (cursorImage != null)
                    cursorImage.enabled = false;
                return;
            }

            Ray ray = Camera.main.ScreenPointToRay(Mouse.current.position.ReadValue());
            Plane panelPlane = new Plane(rootRect.forward, rootRect.position);
            if (!panelPlane.Raycast(ray, out float enter) || enter <= 0f)
            {
                if (cursorImage != null)
                    cursorImage.enabled = false;
                return;
            }

            Vector3 hitWorld = ray.GetPoint(enter);
            Vector3 hitLocal = rootRect.InverseTransformPoint(hitWorld);
            Rect paddedRect = rootRect.rect;
            paddedRect.xMin -= 20f;
            paddedRect.xMax += 20f;
            paddedRect.yMin -= 20f;
            paddedRect.yMax += 20f;

            bool insidePanel = paddedRect.Contains(new Vector2(hitLocal.x, hitLocal.y));
            if (cursorImage != null)
            {
                cursorImage.enabled = insidePanel;
                if (insidePanel)
                    cursorTransform.localPosition = new Vector3(hitLocal.x, hitLocal.y, -2f);
            }

            if (!insidePanel)
                return;

            bool clicked = Mouse.current.leftButton.wasPressedThisFrame && (Time.time - lastTapTime >= tapCooldown);
            for (int i = 0; i < buttons.Count; i++)
            {
                PokeButton btn = buttons[i];
                if (!btn.rect.gameObject.activeInHierarchy)
                    continue;
                Vector3 localInBtn = btn.rect.InverseTransformPoint(hitWorld);
                if (btn.rect.rect.Contains(new Vector2(localInBtn.x, localInBtn.y)))
                {
                    btn.pressAnim = Mathf.Max(btn.pressAnim, 0.3f);
                    if (clicked)
                    {
                        btn.pressAnim = 1f;
                        lastTapTime = Time.time;
                        btn.onClick?.Invoke();
                    }
                }
            }
            return;
        }

        if (currentAlpha < 0.5f || handSubsystem == null || !handSubsystem.running || !handSubsystem.rightHand.isTracked)
        {
            if (cursorImage != null)
                cursorImage.enabled = false;
            wasPoking = false;
            return;
        }

        XRHandJoint indexTip = handSubsystem.rightHand.GetJoint(XRHandJointID.IndexTip);
        if (!indexTip.TryGetPose(out Pose tipPose))
        {
            if (cursorImage != null)
                cursorImage.enabled = false;
            wasPoking = false;
            return;
        }

        Vector3 tipWorld = ToWorldPos(tipPose.position);
        Vector3 tipInRoot = rootRect.InverseTransformPoint(tipWorld);
        float zDistMeters = Mathf.Abs(tipInRoot.z) * panelScale;

        bool nearPanel = zDistMeters <= hoverDepth;
        if (cursorImage != null)
        {
            cursorImage.enabled = nearPanel;
            if (nearPanel)
            {
                cursorTransform.localPosition = new Vector3(tipInRoot.x, tipInRoot.y, -2f);
            }
        }

        bool isPokingNow = zDistMeters <= pokeDepth;
        bool triggeredThisFrame = isPokingNow && !wasPoking && (Time.time - lastTapTime >= tapCooldown);

        for (int i = 0; i < buttons.Count; i++)
        {
            PokeButton btn = buttons[i];
            if (!btn.rect.gameObject.activeInHierarchy)
                continue;
            Vector3 localInBtn = btn.rect.InverseTransformPoint(tipWorld);
            bool insideXY = btn.rect.rect.Contains(new Vector2(localInBtn.x, localInBtn.y));

            if (nearPanel && insideXY)
            {
                if (!isPokingNow)
                    btn.pressAnim = Mathf.Max(btn.pressAnim, 0.3f);

                if (triggeredThisFrame)
                {
                    btn.pressAnim = 1f;
                    lastTapTime = Time.time;
                    btn.onClick?.Invoke();
                }
            }
        }

        wasPoking = isPokingNow;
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
        GameObject go = new GameObject(name);
        go.transform.SetParent(parent, false);
        go.AddComponent<RectTransform>();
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
}
