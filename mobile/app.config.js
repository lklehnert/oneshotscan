const { withAppBuildGradle, withGradleProperties, withXcodeProject } = require('expo/config-plugins');

// The Expo template signs release builds with the debug keystore. Leave them
// unsigned here so only the isolated signing step ever sees the upload key.
function androidBuild(config) {
  config = withGradleProperties(config, (result) => {
    const arch = result.modResults.find((item) => item.key === 'reactNativeArchitectures');
    if (!arch) throw new Error('Missing reactNativeArchitectures');
    arch.value = 'arm64-v8a,x86_64';
    return result;
  });
  return withAppBuildGradle(config, (result) => {
    const gradle = result.modResults;
    const release = /(release\s*\{[^{}]*?)signingConfig signingConfigs\.debug/;
    gradle.contents = gradle.contents.replace(release, '$1signingConfig null');
    if (!/release\s*\{[^{}]*?signingConfig null/.test(gradle.contents)) {
      throw new Error('Check Android release signing in the Expo template');
    }
    // Metro needs network access in development. Release builds run entirely on device.
    const manifest = "android.sourceSets.release.manifest.srcFile '../../modules/scanner/android/ReleaseManifest.xml'";
    if (!gradle.contents.includes(manifest)) gradle.contents += `\n${manifest}\n`;
    return result;
  });
}

const id = 'de.oneshotscan.app';

// Set manual signing on the application target only. Pods keep their own settings.
function iosBuild(config) {
  if (!process.env.MOBILE_SIGNING) return config;
  return withXcodeProject(config, (result) => {
    const configs = result.modResults.pbxXCBuildConfigurationSection();
    const release = Object.values(configs).find((entry) =>
      entry.name === 'Release' && entry.buildSettings.PRODUCT_BUNDLE_IDENTIFIER?.replaceAll('"', '') === id);
    if (!release) throw new Error('Missing iOS Release configuration');
    Object.assign(release.buildSettings, {
      CODE_SIGN_STYLE: 'Manual',
      CODE_SIGN_IDENTITY: '"$(SCAN_IDENTITY)"',
      '"CODE_SIGN_IDENTITY[sdk=iphoneos*]"': '"$(SCAN_IDENTITY)"',
      DEVELOPMENT_TEAM: '"$(SCAN_TEAM)"',
      PROVISIONING_PROFILE_SPECIFIER: '"$(SCAN_PROFILE)"',
    });
    return result;
  });
}

const build = process.env.MOBILE_BUILD_NUMBER || process.env.GITHUB_RUN_NUMBER || '1';
module.exports = {
  name: 'oneshotscan',
  slug: 'oneshotscan',
  icon: './icon.png',
  version: require('./package.json').version,
  ios: {
    // Match the iOS version prepared in App Store Connect.
    version: '1.0',
    bundleIdentifier: id,
    buildNumber: build,
    infoPlist: { NSCameraUsageDescription: 'Scan document pages with the camera.' },
  },
  android: {
    package: id,
    versionCode: Number(build),
    blockedPermissions: [
      'android.permission.READ_EXTERNAL_STORAGE',
      'android.permission.WRITE_EXTERNAL_STORAGE',
      'android.permission.SYSTEM_ALERT_WINDOW',
      'android.permission.RECORD_AUDIO',
    ],
  },
  plugins: [androidBuild, iosBuild],
};
