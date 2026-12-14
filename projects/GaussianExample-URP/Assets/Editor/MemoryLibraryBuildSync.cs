using System;
using System.Diagnostics;
using System.IO;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Debug = UnityEngine.Debug;

/// <summary>
/// Synchronizes MemoryLibraryController entries from Assets/StreamingAssets before
/// Android/Quest builds so referenceImagePath values are serialized into the scene
/// inside the APK (where Directory.GetFiles(Application.streamingAssetsPath) cannot run).
/// </summary>
public sealed class MemoryLibraryBuildSync : IPreprocessBuildWithReport
{
    private const string PrimaryScenePath = "Assets/GSTestScene.unity";

    public int callbackOrder => 0;

    public void OnPreprocessBuild(BuildReport report)
    {
        PhotoNativeImporter.EnsureSettings();
        SyncSceneLibrary(saveIfModified: true);
    }

    [MenuItem("Glimpse of a Memory/Sync Reference Photos in Scene")]
    public static void SyncFromMenu()
    {
        PhotoNativeImporter.EnsureSettings();
        SyncSceneLibrary(saveIfModified: true);
    }

    [MenuItem("Glimpse of a Memory/Generate Missing Sound Maps (Auto-Detect)")]
    public static void GenerateMissingSoundMapsMenu()
    {
        string projectDir = Path.GetFullPath(Path.Combine(Application.dataPath, ".."));
        string repoRoot = Path.GetFullPath(Path.Combine(projectDir, "..", ".."));
        string builder = Path.Combine(repoRoot, "Tools", "LocalizedSound", "sound_map_builder.py");
        if (!File.Exists(builder))
        {
            Debug.LogWarning($"[MemoryLibraryBuildSync] Sound map builder not found at {builder}");
            return;
        }

        string python = FindPythonExecutable();
        if (string.IsNullOrEmpty(python))
        {
            Debug.LogWarning("[MemoryLibraryBuildSync] Python 3 not found. Run Tools/LocalizedSound/sound_map_builder.py --detect --missing-only manually.");
            return;
        }

        var psi = new ProcessStartInfo
        {
            FileName = python,
            Arguments = $"\"{builder}\" --detect --missing-only --project \"{projectDir}\"",
            WorkingDirectory = repoRoot,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
        };

        try
        {
            using Process proc = Process.Start(psi);
            string stdout = proc.StandardOutput.ReadToEnd();
            string stderr = proc.StandardError.ReadToEnd();
            proc.WaitForExit();
            if (!string.IsNullOrEmpty(stdout))
                Debug.Log($"[SoundMapBuilder]\n{stdout.Trim()}");
            if (proc.ExitCode != 0)
                Debug.LogWarning($"[SoundMapBuilder] Exited with code {proc.ExitCode}:\n{stderr.Trim()}");
            else
                AssetDatabase.Refresh();
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[MemoryLibraryBuildSync] Failed to run sound map builder: {ex.Message}");
        }
    }

    private static string FindPythonExecutable()
    {
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string[] candidates =
        {
            Path.Combine(home, "Desktop", "lab", "glimpse of a memory", "apple sharp ", "ml-sharp", ".venv", "bin", "python"),
            "/usr/local/bin/python3",
            "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3",
            "python3",
        };
        foreach (string c in candidates)
        {
            if (c == "python3" || File.Exists(c))
                return c;
        }
        return null;
    }

    private static void SyncSceneLibrary(bool saveIfModified)
    {
        Scene active = SceneManager.GetActiveScene();
        if (active.IsValid() && active.path == PrimaryScenePath)
        {
            if (SyncControllersInScene(active) && saveIfModified)
            {
                EditorSceneManager.MarkSceneDirty(active);
                EditorSceneManager.SaveScene(active);
            }
            return;
        }

        if (!System.IO.File.Exists(PrimaryScenePath))
            return;

        Scene opened = EditorSceneManager.OpenScene(PrimaryScenePath, OpenSceneMode.Additive);
        try
        {
            if (SyncControllersInScene(opened) && saveIfModified)
            {
                EditorSceneManager.MarkSceneDirty(opened);
                EditorSceneManager.SaveScene(opened);
            }
        }
        finally
        {
            EditorSceneManager.CloseScene(opened, true);
        }
        CheckMissingSoundMaps();
    }

    private static void CheckMissingSoundMaps()
    {
        string sa = Application.streamingAssetsPath;
        if (!Directory.Exists(sa))
            return;

        string mapsDir = Path.Combine(sa, "SoundMaps");
        string[] plys = Directory.GetFiles(sa, "*.ply", SearchOption.TopDirectoryOnly);
        foreach (string ply in plys)
        {
            string baseName = Path.GetFileNameWithoutExtension(ply);
            string mapPath = Path.Combine(mapsDir, baseName + ".sounds.json");
            if (!File.Exists(mapPath))
            {
                Debug.LogWarning($"[MemoryLibraryBuildSync] Missing sound map for '{baseName}.ply'. Use 'Glimpse of a Memory/Generate Missing Sound Maps (Auto-Detect)' to generate it.");
            }
        }
    }

    private static bool SyncControllersInScene(Scene scene)
    {
        bool changed = false;
        GameObject[] roots = scene.GetRootGameObjects();
        for (int i = 0; i < roots.Length; i++)
        {
            MemoryLibraryController[] controllers = roots[i].GetComponentsInChildren<MemoryLibraryController>(true);
            for (int c = 0; c < controllers.Length; c++)
            {
                Undo.RecordObject(controllers[c], "Sync MemoryLibrary From StreamingAssets");
                controllers[c].RefreshFromStreamingAssets();
                EditorUtility.SetDirty(controllers[c]);
                changed = true;
            }
        }
        return changed;
    }
}
