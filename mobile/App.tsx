import { requireNativeModule } from 'expo';
import { shareAsync } from 'expo-sharing';
import { useEffect, useReducer, useRef, useState } from 'react';
import {
  ActivityIndicator, Alert, BackHandler, FlatList, Image, Linking, Platform,
  Pressable, StatusBar, StyleSheet, Text, View, useColorScheme,
} from 'react-native';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';
import { empty, update } from './pages';

const scanner = requireNativeModule<{
  capture(): Promise<string[]>;
  openPrivacy(): Promise<void>;
  exportPdf(pages: string[]): Promise<string>;
  save(pdf: string): Promise<boolean>;
  discard(pages: string[]): Promise<void>;
  clean(): Promise<void>;
}>('Scanner');

const android = Platform.OS === 'android';
const german = Intl.DateTimeFormat().resolvedOptions().locale.startsWith('de');
const label = (en: string, de: string) => german ? de : en;
const cancel = label('Cancel', 'Abbrechen');
const settings = label('Settings', 'Einstellungen');
const remove = label('Delete', 'Löschen');

function Action({ title, onPress, danger = false }: { title: string; onPress: () => void; danger?: boolean }) {
  const dark = useColorScheme() === 'dark';
  const accent = dark ? '#9ecaff' : '#005eba';
  const destructive = dark ? '#ff938b' : '#b42016';
  return (
    <Pressable accessibilityRole="button" onPress={onPress} android_ripple={{ color: '#80808040' }}
      style={({ pressed }) => [styles.action, pressed && !android && { opacity: 0.5 }]}>
      <Text style={[styles.label, { color: danger ? destructive : accent }]}>{title}</Text>
    </Pressable>
  );
}

function Scan() {
  const [doc, dispatch] = useReducer(update, empty);
  const { pages, current } = doc;
  const [editing, setEditing] = useState(false);
  const [busy, setBusy] = useState(true);
  const [denied, setDenied] = useState(false);
  const [saved, setSaved] = useState(false);
  const locked = useRef(false);
  const started = useRef(false);
  const strip = useRef<FlatList<string>>(null);
  const dark = useColorScheme() === 'dark';
  const ink = { color: dark ? 'white' : 'black' };

  async function run(operation: () => Promise<void>, error: string) {
    if (locked.current) return;
    locked.current = true;
    setBusy(true);
    setEditing(false);
    setSaved(false);
    try {
      await operation();
    } catch (reason) {
      if ((reason as { code?: string })?.code === 'PERMISSION') {
        setDenied(true);
        Alert.alert(label('Camera access required', 'Kamerazugriff erforderlich'), undefined, [
          { text: cancel, style: 'cancel' }, { text: settings, onPress: () => Linking.openSettings() },
        ]);
      } else {
        Alert.alert(error);
      }
    } finally {
      locked.current = false;
      setBusy(false);
    }
  }

  function capture(first = false) {
    return run(async () => {
      if (first) await scanner.clean().catch(() => { /* Cache eviction is best effort. */ });
      const batch = await scanner.capture();
      setDenied(false);
      dispatch({ type: 'add', pages: batch });
    }, label('Document camera unavailable', 'Dokumentkamera nicht verfügbar'));
  }

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    void capture(true);
  }, []);

  useEffect(() => {
    if (pages.length > 1 && !busy) {
      strip.current?.scrollToIndex({ index: current, viewPosition: 0.5, animated: false });
    }
  }, [pages, current, busy]);

  useEffect(() => setSaved(false), [pages]);

  function discard(all: boolean) {
    const title = all ? label('Discard scan?', 'Scan verwerfen?') : label('Delete page?', 'Seite löschen?');
    Alert.alert(title, undefined, [
      { text: cancel, style: 'cancel' },
      { text: remove, style: 'destructive', onPress: () => {
        const deleted = all ? pages : pages.slice(current, current + 1);
        void scanner.discard(deleted).catch(() => { /* Retried on next launch. */ });
        dispatch({ type: all ? 'reset' : 'remove' });
        setEditing(false);
        if (all || pages.length === 1) void capture();
      } },
    ]);
  }

  useEffect(() => {
    const handler = BackHandler.addEventListener('hardwareBackPress', () => {
      if (locked.current) return true;
      if (editing) setEditing(false);
      else if (pages.length) discard(true);
      else return false;
      return true;
    });
    return () => handler.remove();
  });

  function exportPdf(save: boolean) {
    return run(async () => {
      const pdf = doc.pdf ?? await scanner.exportPdf(pages);
      dispatch({ type: 'exported', pdf });
      if (save) setSaved(await scanner.save(pdf));
      else await shareAsync(pdf, { mimeType: 'application/pdf', UTI: 'com.adobe.pdf' });
    }, label('Could not export PDF', 'PDF-Export fehlgeschlagen'));
  }

  return (
    <SafeAreaView style={[styles.root, { backgroundColor: dark ? '#121212' : 'white' }]}>
      <StatusBar barStyle={dark ? 'light-content' : 'dark-content'} />
      {busy ? (
        <View style={styles.center}><ActivityIndicator size="large" /></View>
      ) : !pages.length ? (
        <View style={styles.center}>
          <Action title={label('Scan', 'Scannen')} onPress={() => capture()} />
          {!android && <Action title={label('Privacy', 'Datenschutz')} onPress={() => scanner.openPrivacy()} />}
          {denied && <Action title={settings} onPress={() => Linking.openSettings()} />}
        </View>
      ) : (
        <>
          <View style={styles.bar}>
            <Action title={label('New', 'Neu')} onPress={() => discard(true)} />
            <Text style={ink} accessibilityLiveRegion="polite">{current + 1} / {pages.length}</Text>
            <Action title={label('+ Page', '+ Seite')} onPress={() => capture()} />
          </View>
          <Image source={{ uri: pages[current] }} resizeMode="contain" resizeMethod="resize"
            style={[styles.page, { backgroundColor: dark ? 'black' : '#ededed' }]} />
          {pages.length > 1 && (
            <FlatList horizontal data={pages} ref={strip} extraData={current} style={styles.strip}
              keyExtractor={uri => uri} getItemLayout={(_, index) => ({ index, length: 60, offset: index * 60 })}
              renderItem={({ item, index }) => (
                <Pressable accessibilityRole="button" accessibilityState={{ selected: index === current }}
                  accessibilityLabel={`${label('Page', 'Seite')} ${index + 1}`}
                  onPress={() => dispatch({ type: 'select', index })}
                  style={[styles.thumb, index === current && { borderColor: ink.color }]}>
                  <Image style={styles.root} resizeMode="contain" resizeMethod="resize" source={{ uri: item }} />
                </Pressable>
              )} />
          )}
          {editing ? (
            <View style={styles.bar}>
              {current > 0 && <Action title={label('Earlier', 'Früher')} onPress={() => dispatch({ type: 'move', by: -1 })} />}
              {current + 1 < pages.length && <Action title={label('Later', 'Später')} onPress={() => dispatch({ type: 'move', by: 1 })} />}
              <Action title={remove} danger onPress={() => discard(false)} />
              <Action title={label('Done', 'Fertig')} onPress={() => setEditing(false)} />
            </View>
          ) : (
            <View style={styles.bar}>
              <Action title={label('Edit', 'Bearbeiten')} onPress={() => setEditing(true)} />
              {android && <Action title={saved ? label('Saved', 'Gespeichert') : label('Save PDF', 'PDF sichern')}
                onPress={() => exportPdf(true)} />}
              <Action title={label('Share PDF', 'PDF teilen')} onPress={() => exportPdf(false)} />
            </View>
          )}
        </>
      )}
    </SafeAreaView>
  );
}

export default function App() {
  return <SafeAreaProvider><Scan /></SafeAreaProvider>;
}

const styles = StyleSheet.create({
  root: { flex: 1 },
  center: { flex: 1, justifyContent: 'center', alignItems: 'center' },
  page: { flex: 1, width: '100%' },
  bar: { flexDirection: 'row', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', paddingHorizontal: 4 },
  action: { paddingHorizontal: 10, paddingVertical: 12, minHeight: 48, justifyContent: 'center' },
  label: { fontSize: android ? 15 : 17, fontWeight: '500' },
  strip: { flexGrow: 0, height: 80 },
  thumb: { width: 52, marginHorizontal: 4, marginVertical: 6, padding: 2, borderWidth: 2, borderColor: 'transparent' },
});
