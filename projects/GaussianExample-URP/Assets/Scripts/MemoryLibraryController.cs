using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using GaussianSplatting.Runtime;

/// <summary>
/// Manages a library of Gaussian Splat (.ply) memories stored in Assets/StreamingAssets
/// and lets the user switch between them smoothly at runtime.
/// </summary>
[DisallowMultipleComponent]
public class MemoryLibraryController : MonoBehaviour
{
    [Serializable]
    public struct MemoryEntry
    {
        public string displayName;
        public string sourcePath;
        [Tooltip("Relative path inside StreamingAssets to the printed photo (.jpg/.jpeg/.png) that triggers this memory.")]
        public string referenceImagePath;
        [Tooltip("Approximate physical width of the printed photo in meters (used for 3D placement and border framing).")]
        public float physicalWidthMeters;
    }

    [Header("References")]
    [SerializeField] private GaussianSplatRenderer splat;
    [SerializeField] private MemoryOpacityController opacityController;
    [SerializeField] private MemoryMaterialisationController materialisationController;

    [Header("Transition")]
    [SerializeField] private float dissolveOutDuration = 0.65f;

    [Header("Memory Library (.ply files in StreamingAssets)")]
    [SerializeField] private List<MemoryEntry> memories = new();

    private Coroutine transitionCoroutine;

    public IReadOnlyList<MemoryEntry> Memories => memories;
    public int ActiveIndex { get; private set; } = -1;
    public bool IsMemoryVisible => splat != null && splat.enabled && ActiveIndex >= 0;

    public event Action<int> OnMemoryChanged;
    public event Action OnMemoryClosed;
    public event Action OnLibraryUpdated;

    private void Awake()
    {
        if (splat == null)
            splat = GetComponent<GaussianSplatRenderer>();

        if (opacityController == null)
            opacityController = GetComponent<MemoryOpacityController>();

        if (materialisationController == null)
            materialisationController = GetComponent<MemoryMaterialisationController>();

        RefreshFromStreamingAssets();
    }

#if UNITY_EDITOR
    private void OnValidate()
    {
        RefreshFromStreamingAssets();
    }
#endif

    /// <summary>
    /// Scans StreamingAssets (when accessible on disk) and syncs the selectable
    /// library strictly to the .ply files currently present there, preserving any
    /// custom display names while keeping the serialized list intact on Android builds.
    /// </summary>
    [ContextMenu("Refresh PLY List From StreamingAssets")]
    public void RefreshFromStreamingAssets()
    {
        if (memories == null)
            memories = new List<MemoryEntry>();

        string streamingPath = Application.streamingAssetsPath;
        if (!string.IsNullOrEmpty(streamingPath) && Directory.Exists(streamingPath))
        {
            Dictionary<string, MemoryEntry> existingEntries = new(StringComparer.Ordinal);
            for (int i = 0; i < memories.Count; i++)
            {
                if (!string.IsNullOrEmpty(memories[i].sourcePath))
                    existingEntries[memories[i].sourcePath] = memories[i];
            }

            Dictionary<string, string> imagesByBaseName = new(StringComparer.OrdinalIgnoreCase);
            string[] allFiles = Directory.GetFiles(streamingPath, "*.*", SearchOption.AllDirectories);
            Array.Sort(allFiles, StringComparer.OrdinalIgnoreCase);
            for (int i = 0; i < allFiles.Length; i++)
            {
                string ext = Path.GetExtension(allFiles[i]);
                if (!string.Equals(ext, ".jpg", StringComparison.OrdinalIgnoreCase) &&
                    !string.Equals(ext, ".jpeg", StringComparison.OrdinalIgnoreCase) &&
                    !string.Equals(ext, ".png", StringComparison.OrdinalIgnoreCase))
                    continue;

                string baseName = Path.GetFileNameWithoutExtension(allFiles[i]);
                string relImagePath = Path.GetRelativePath(streamingPath, allFiles[i]).Replace('\\', '/');
                if (!imagesByBaseName.ContainsKey(baseName))
                    imagesByBaseName[baseName] = relImagePath;
            }

            string[] plyFiles = Directory.GetFiles(streamingPath, "*.ply", SearchOption.AllDirectories);
            Array.Sort(plyFiles, StringComparer.OrdinalIgnoreCase);

            memories.Clear();
            for (int i = 0; i < plyFiles.Length; i++)
            {
                string relPath = Path.GetRelativePath(streamingPath, plyFiles[i]).Replace('\\', '/');
                string baseName = Path.GetFileNameWithoutExtension(plyFiles[i]);
                bool hadExisting = existingEntries.TryGetValue(relPath, out MemoryEntry prev);

                string displayName = hadExisting && !string.IsNullOrWhiteSpace(prev.displayName)
                    ? prev.displayName
                    : FormatDisplayName(baseName);

                string refImage = string.Empty;
                if (hadExisting && !string.IsNullOrWhiteSpace(prev.referenceImagePath))
                {
                    string prevFull = Path.Combine(streamingPath, prev.referenceImagePath);
                    if (File.Exists(prevFull))
                        refImage = prev.referenceImagePath;
                }
                if (string.IsNullOrEmpty(refImage) && imagesByBaseName.TryGetValue(baseName, out string matchedImage))
                    refImage = matchedImage;

                float physicalWidth = hadExisting && prev.physicalWidthMeters > 0.01f
                    ? prev.physicalWidthMeters
                    : 0.18f;

                memories.Add(new MemoryEntry
                {
                    displayName = displayName,
                    sourcePath = relPath,
                    referenceImagePath = refImage,
                    physicalWidthMeters = physicalWidth
                });
            }
        }

        SyncActiveIndex();
        OnLibraryUpdated?.Invoke();
    }

    public void SelectMemory(int index)
    {
        Camera cam = Camera.main;
        if (cam != null)
        {
            Vector3 flatForward = Vector3.ProjectOnPlane(cam.transform.forward, Vector3.up);
            if (flatForward.sqrMagnitude < 1e-5f)
                flatForward = Vector3.forward;

            Quaternion splatRot = Quaternion.LookRotation(flatForward.normalized, Vector3.up) * Quaternion.Euler(0f, 0f, 180f);
            SelectMemoryInternal(index, true, cam.transform.position, splatRot);
            return;
        }

        SelectMemoryInternal(index, false, Vector3.zero, Quaternion.identity);
    }

    /// <summary>
    /// Opens the selected memory and places its splat at the requested world pose
    /// (used when opening a memory directly from a recognized printed photograph).
    /// </summary>
    public void SelectMemoryAtPose(int index, Vector3 worldPosition, Quaternion worldRotation)
    {
        SelectMemoryInternal(index, true, worldPosition, worldRotation);
    }

    /// <summary>
    /// Smoothly dissolves out and hides the currently active Gaussian Splat memory,
    /// firing OnMemoryClosed so photo scanning can resume.
    /// </summary>
    public void CloseMemory()
    {
        if (transitionCoroutine != null)
            StopCoroutine(transitionCoroutine);

        if (splat == null || !splat.enabled)
        {
            ActiveIndex = -1;
            OnMemoryClosed?.Invoke();
            return;
        }

        transitionCoroutine = StartCoroutine(CloseMemoryCoroutine());
    }

    private IEnumerator CloseMemoryCoroutine()
    {
        if (splat.HasValidRenderSetup && dissolveOutDuration > 0.01f)
        {
            float startReveal = opacityController != null ? opacityController.RevealProgress : 1f;
            float elapsed = 0f;

            while (elapsed < dissolveOutDuration)
            {
                elapsed += Time.deltaTime;
                float t = Mathf.SmoothStep(0f, 1f, Mathf.Clamp01(elapsed / dissolveOutDuration));
                float factor = 1f - t;

                opacityController?.SetRevealProgress(startReveal * factor);
                materialisationController?.SetExternalDissolveFactor(factor);
                yield return null;
            }
        }

        opacityController?.HideMemory();
        materialisationController?.SetExternalDissolveFactor(1f);
        splat.enabled = false;
        ActiveIndex = -1;
        transitionCoroutine = null;
        OnMemoryClosed?.Invoke();
    }

    private void SelectMemoryInternal(int index, bool applyPose, Vector3 worldPosition, Quaternion worldRotation)
    {
        if (splat == null || memories == null || index < 0 || index >= memories.Count)
            return;

        MemoryEntry entry = memories[index];
        bool wasDisabled = !splat.enabled;

        ActiveIndex = index;
        OnMemoryChanged?.Invoke(index);

        if (transitionCoroutine != null)
            StopCoroutine(transitionCoroutine);

        transitionCoroutine = StartCoroutine(TransitionToMemoryCoroutine(entry, wasDisabled, applyPose, worldPosition, worldRotation));
    }

    private IEnumerator TransitionToMemoryCoroutine(
        MemoryEntry entry,
        bool wasDisabled,
        bool applyPose,
        Vector3 worldPosition,
        Quaternion worldRotation)
    {
        bool needsReload = !string.Equals(splat.m_SourcePath, entry.sourcePath, StringComparison.Ordinal);

        if (!wasDisabled && needsReload && splat.HasValidRenderSetup && dissolveOutDuration > 0.01f)
        {
            float startReveal = opacityController != null ? opacityController.RevealProgress : 1f;
            float elapsed = 0f;

            while (elapsed < dissolveOutDuration)
            {
                elapsed += Time.deltaTime;
                float t = Mathf.SmoothStep(0f, 1f, Mathf.Clamp01(elapsed / dissolveOutDuration));
                float factor = 1f - t;

                opacityController?.SetRevealProgress(startReveal * factor);
                materialisationController?.SetExternalDissolveFactor(factor);
                yield return null;
            }
        }

        if (applyPose)
            splat.transform.SetPositionAndRotation(worldPosition, worldRotation);

        if (wasDisabled)
            splat.enabled = true;

        if (needsReload)
        {
            splat.m_SourcePath = entry.sourcePath;
            splat.Reload();

            float waitElapsed = 0f;
            while (splat.isLoading && waitElapsed < 5f)
            {
                waitElapsed += Time.deltaTime;
                yield return null;
            }
        }

        materialisationController?.SetExternalDissolveFactor(1f);
        opacityController?.RestoreMemory();
        materialisationController?.RestartMaterialisation();
        transitionCoroutine = null;
    }

    private void SyncActiveIndex()
    {
        if (splat == null || memories == null)
        {
            ActiveIndex = -1;
            return;
        }

        for (int i = 0; i < memories.Count; i++)
        {
            if (string.Equals(memories[i].sourcePath, splat.m_SourcePath, StringComparison.Ordinal))
            {
                ActiveIndex = i;
                return;
            }
        }

        ActiveIndex = memories.Count > 0 ? 0 : -1;
    }

    private static string FormatDisplayName(string rawName)
    {
        if (string.IsNullOrWhiteSpace(rawName))
            return "Memory";

        return rawName.Replace('_', ' ').Replace('-', ' ').Trim();
    }
}
