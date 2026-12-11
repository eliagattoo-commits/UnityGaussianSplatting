using UnityEditor;

public sealed class PhotoNativeImporter : AssetPostprocessor
{
    private const string AndroidPath = "Assets/Plugins/Android/arm64-v8a/libPhotoOpenCV.so";

    private void OnPreprocessAsset()
    {
        if (assetImporter is PluginImporter importer && assetPath == AndroidPath)
            Configure(importer);
    }

    public static void EnsureSettings()
    {
        if (AssetImporter.GetAtPath(AndroidPath) is not PluginImporter importer)
            return;

        Configure(importer);
        importer.SaveAndReimport();
    }

    private static void Configure(PluginImporter importer)
    {
        importer.SetCompatibleWithAnyPlatform(false);
        importer.SetCompatibleWithEditor(false);
        importer.SetCompatibleWithPlatform(BuildTarget.Android, true);
        importer.SetCompatibleWithPlatform(BuildTarget.StandaloneWindows64, false);
        importer.SetCompatibleWithPlatform(BuildTarget.StandaloneWindows, false);
        importer.SetCompatibleWithPlatform(BuildTarget.StandaloneLinux64, false);
        importer.SetCompatibleWithPlatform(BuildTarget.StandaloneOSX, false);
        importer.SetPlatformData(BuildTarget.Android, "CPU", "ARM64");
    }
}
