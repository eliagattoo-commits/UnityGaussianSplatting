using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using GaussianSplatting.Runtime;

/// <summary>
/// Manages a library of Gaussian Splat (.ply) memories stored in Assets/StreamingAssets
/// (or custom paths) and lets the user switch between them at runtime.
/// </summary>
[DisallowMultipleComponent]
public class MemoryLibraryController : MonoBehaviour
{
    [Serializable]
    public struct MemoryEntry
    {
        public string displayName;
        public string sourcePath;
    }

    [Header("References")]
    [SerializeField] private GaussianSplatRenderer splat;
    [SerializeField] private MemoryOpacityController opacityController;
    [SerializeField] private MemoryMaterialisationController materialisationController;

    [Header("Memory Library (.ply files in StreamingAssets)")]
    [SerializeField] private List<MemoryEntry> memories = new();

    public IReadOnlyList<MemoryEntry> Memories => memories;
    public int ActiveIndex { get; private set; } = -1;

    public event Action<int> OnMemoryChanged;

    private void Awake()
    {
        if (splat == null)
            splat = GetComponent<GaussianSplatRenderer>();

        if (opacityController == null)
            opacityController = GetComponent<MemoryOpacityController>();

        if (materialisationController == null)
            materialisationController = GetComponent<MemoryMaterialisationController>();

        RefreshFromStreamingAssets();
        SyncActiveIndex();
    }

#if UNITY_EDITOR
    private void OnValidate()
    {
        RefreshFromStreamingAssets();
    }
#endif

    /// <summary>
    /// Scans StreamingAssets (when accessible on disk) and merges any .ply files
    /// into the selectable library while preserving Inspector-configured entries for Android builds.
    /// </summary>
    [ContextMenu("Refresh PLY List From StreamingAssets")]
    public void RefreshFromStreamingAssets()
    {
        if (memories == null)
            memories = new List<MemoryEntry>();

        string streamingPath = Application.streamingAssetsPath;
        if (!string.IsNullOrEmpty(streamingPath) && Directory.Exists(streamingPath))
        {
            string[] plyFiles = Directory.GetFiles(streamingPath, "*.ply", SearchOption.AllDirectories);
            Array.Sort(plyFiles, StringComparer.OrdinalIgnoreCase);

            for (int i = 0; i < plyFiles.Length; i++)
            {
                string relPath = Path.GetRelativePath(streamingPath, plyFiles[i]).Replace('\\', '/');
                if (!ContainsSourcePath(relPath))
                {
                    memories.Add(new MemoryEntry
                    {
                        displayName = FormatDisplayName(Path.GetFileNameWithoutExtension(plyFiles[i])),
                        sourcePath = relPath
                    });
                }
            }
        }

        if (splat != null && !string.IsNullOrWhiteSpace(splat.m_SourcePath) && !ContainsSourcePath(splat.m_SourcePath))
        {
            memories.Insert(0, new MemoryEntry
            {
                displayName = FormatDisplayName(Path.GetFileNameWithoutExtension(splat.m_SourcePath)),
                sourcePath = splat.m_SourcePath
            });
        }
    }

    public void SelectMemory(int index)
    {
        if (splat == null || memories == null || index < 0 || index >= memories.Count)
            return;

        MemoryEntry entry = memories[index];
        ActiveIndex = index;

        if (!string.Equals(splat.m_SourcePath, entry.sourcePath, StringComparison.Ordinal))
        {
            splat.m_SourcePath = entry.sourcePath;
            splat.Reload();
        }

        opacityController?.RestoreMemory();
        materialisationController?.RestartMaterialisation();
        OnMemoryChanged?.Invoke(index);
    }

    private void SyncActiveIndex()
    {
        if (splat == null || memories == null)
            return;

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

    private bool ContainsSourcePath(string path)
    {
        for (int i = 0; i < memories.Count; i++)
        {
            if (string.Equals(memories[i].sourcePath, path, StringComparison.Ordinal))
                return true;
        }
        return false;
    }

    private static string FormatDisplayName(string rawName)
    {
        if (string.IsNullOrWhiteSpace(rawName))
            return "Memory";

        return rawName.Replace('_', ' ').Replace('-', ' ').Trim();
    }
}
