using System.Collections.Generic;
using UnityEngine;
using UnityEngine.InputSystem.XR;
using UnityEngine.XR;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;
using UnityEngine.XR.Interaction.Toolkit.Inputs.Simulation;

/// <summary>
/// Configures the active XR camera for Mixed Reality passthrough compositing,
/// ensures head-tracking InputActions on TrackedPoseDriver are enabled,
/// disables XRInteractionSimulator on real XR hardware, and enables AR Foundation
/// components only when running on an XR device.
/// </summary>
[DisallowMultipleComponent]
public class MixedRealityPassthroughSetup : MonoBehaviour
{
    [Header("Camera")]
    [SerializeField] private Camera targetCamera;
    [SerializeField] private bool clearSkybox = true;
    [SerializeField] private bool disableFog = true;

    [Header("AR Foundation (Device Only)")]
    [SerializeField] private ARSession arSession;
    [SerializeField] private ARCameraManager arCameraManager;
    [SerializeField] private ARInputManager arInputManager;

    private static readonly List<XRSessionSubsystem> s_ActiveSessions = new();
    private static readonly List<XRCameraSubsystem> s_ActiveCameras = new();
    private static readonly List<XRInputSubsystem> s_ActiveInputs = new();

    private void Awake()
    {
        ApplyPassthroughCameraSettings();
        EnsureHeadTrackingEnabled();
        ConfigureARComponents();
    }

    private void OnEnable()
    {
        ApplyPassthroughCameraSettings();
        EnsureHeadTrackingEnabled();
    }

    public void ApplyPassthroughCameraSettings()
    {
        Application.runInBackground = true;

        if (targetCamera == null)
            targetCamera = Camera.main != null ? Camera.main : GetComponentInChildren<Camera>();

        if (targetCamera == null)
        {
            Debug.LogWarning("MixedRealityPassthroughSetup: No target camera found.", this);
            return;
        }

        targetCamera.allowHDR = false;
        targetCamera.clearFlags = CameraClearFlags.SolidColor;
        targetCamera.backgroundColor = new Color(0f, 0f, 0f, 0f);

        if (clearSkybox)
            RenderSettings.skybox = null;

        if (disableFog)
            RenderSettings.fog = false;
    }

    private void EnsureHeadTrackingEnabled()
    {
        bool isXRDevice = Application.platform == RuntimePlatform.Android || XRSettings.isDeviceActive;

        if (isXRDevice)
        {
            XRInteractionSimulator simulator = FindFirstObjectByType<XRInteractionSimulator>(FindObjectsInactive.Include);
            if (simulator != null && simulator.gameObject.activeSelf)
                simulator.gameObject.SetActive(false);
        }

        if (targetCamera == null)
            return;

        TrackedPoseDriver poseDriver = targetCamera.GetComponent<TrackedPoseDriver>();
        if (poseDriver != null)
        {
            poseDriver.enabled = true;
            poseDriver.positionInput.action?.Enable();
            poseDriver.rotationInput.action?.Enable();
            poseDriver.trackingStateInput.action?.Enable();
        }
    }

    private void ConfigureARComponents()
    {
        bool isXRDevice = Application.platform == RuntimePlatform.Android || XRSettings.isDeviceActive;

        s_ActiveSessions.Clear();
        s_ActiveCameras.Clear();
        s_ActiveInputs.Clear();

        SubsystemManager.GetSubsystems(s_ActiveSessions);
        SubsystemManager.GetSubsystems(s_ActiveCameras);
        SubsystemManager.GetSubsystems(s_ActiveInputs);

        if (arSession == null)
            arSession = FindFirstObjectByType<ARSession>(FindObjectsInactive.Include);

        if (arInputManager == null)
            arInputManager = FindFirstObjectByType<ARInputManager>(FindObjectsInactive.Include);

        if (arCameraManager == null && targetCamera != null)
            arCameraManager = targetCamera.GetComponent<ARCameraManager>();

        if (arSession != null)
            arSession.enabled = isXRDevice || s_ActiveSessions.Count > 0;

        if (arCameraManager != null)
            arCameraManager.enabled = isXRDevice || s_ActiveCameras.Count > 0;

        if (arInputManager != null)
            arInputManager.enabled = isXRDevice || s_ActiveInputs.Count > 0;
    }
}
