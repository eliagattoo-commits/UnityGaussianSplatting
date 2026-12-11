using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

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
