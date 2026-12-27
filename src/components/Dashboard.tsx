import { useState, useEffect } from 'react';
import { invoke } from '@tauri-apps/api/core';
import Sidebar, { IS_MAC } from './Sidebar';
import HomePanel from './HomePanel';
import ModelManager from './ModelManager';
import TrainingPanel from './TrainingPanel';
import DatasetUpload from './DatasetUpload';
import AnalysisPanel from './AnalysisPanel';
import TestPanel from './TestPanel';
import VersionManager from './VersionManager';
import LaboratoryPanel from './LaboratoryPanel';
import Settings from './Settings';
import FloatingAICoach from './FloatingAICoach';
import GlobalTrainingProgress from './GlobalTrainingProgress';
import AppContextMenu from './ui/AppContextMenu';
import AppWatcher from './applications/AppWatcher';
import { onNavigate } from '../ui/navigationEvents';
import TrainingDashboard from './TrainingDashboard';
import SynapseBuilder from './synapse/SynapseBuilder';
import StudioPanel from './studio/StudioPanel';
import HostingPanel from './hosting/HostingPanel';
import ApplicationsPanel from './applications/ApplicationsPanel';
import TeamPanel from './team/TeamPanel';
import SetupIncompleteBar from './setup/SetupIncompleteBar';
import AccessReminder from '../access/AccessReminder';
import type { TeamInfo } from '../team/team';
import { listen } from '@tauri-apps/api/event';
import { useLanguage } from '../contexts/LanguageContext';
import { useTrainingContext } from '../contexts/TrainingContext';

interface UserData {
  apiKey: string;
  /** Browser-Login: Geraeteschluessel, wird nirgends angezeigt */
  deviceKey?: boolean;
  userId: string;
  email: string;
  team: TeamInfo | null;
  memberName: string | null;
  /** Ende des kostenlosen Zugangs; null = Abo oder Team */
  freeUntil: string | null;
}

interface DashboardProps {
  userData: UserData;
  onLogout: () => void;
  onFinishSetup: () => void;
  onSubscribe: () => void;
}

type View = 'home' | 'models' | 'training' | 'dataset' | 'analysis' | 'tests' | 'versions' | 'settings' | 'laboratory' | 'synapse' | 'studio' | 'hosting' | 'applications' | 'team';

export default function Dashboard({ userData, onLogout, onFinishSetup, onSubscribe }: DashboardProps) {
  const [currentView, setCurrentView] = useState<View>('home');
  const [initialAnalysisVersionId, setInitialAnalysisVersionId] = useState<string | null>(null);

  const {
    state: trainingState,
    setShowDashboard,
    setIsDashMinimized,
    setCurrentJob,
    setCompletedVersionId,
    updateJobStatus,
    clearTraining,
  } = useTrainingContext();

  const renderView = () => {
    switch (currentView) {
      case 'home':
        return (
          <>
            <AccessReminder userId={userData.userId} freeUntil={userData.freeUntil} onSubscribe={onSubscribe} />
            <HomePanel userId={userData.userId} />
          </>
        );
      case 'models':
        return <ModelManager userId={userData.userId} userEmail={userData.email} />;
      case 'training':
        return (
          <TrainingPanel
            userData={userData}
            onNavigateToAnalysis={(versionId) => {
              setInitialAnalysisVersionId(versionId);
              setCurrentView('analysis');
            }}
          />
        );
      case 'dataset':
        return <DatasetUpload />;
      case 'studio':
        return <StudioPanel />;
      case 'analysis':
        return <AnalysisPanel initialVersionId={initialAnalysisVersionId} />;
      case 'tests':
        return <TestPanel userData={userData} />;
      case 'laboratory':
        return <LaboratoryPanel userId={userData.userId} />;
      case 'hosting':
        return <HostingPanel />;
      case 'applications':
        return <ApplicationsPanel />;
      case 'versions':
        return <VersionManager />;
      case 'settings':
        return <Settings userData={userData} onLogout={onLogout} />;
      case 'synapse':
        return <SynapseBuilder userId={userData.userId} />;
      case 'team':
        return userData.team
          ? <TeamPanel apiKey={userData.apiKey} team={userData.team} />
          : <HomePanel userId={userData.userId} />;
      default:
        return <HomePanel userId={userData.userId} />;
    }
  };

  // Globale Navigation (aus Rechtsklick-Menü / Aktionen)
  useEffect(() => onNavigate((view) => setCurrentView(view)), []);

  // Hosting: Schnell-Chat/Tray oeffnen eine Seite im Hauptfenster; Tray-Texte
  // folgen der Sprache der App.
  const { language } = useLanguage();
  useEffect(() => { void invoke('hosting_set_ui_language', { lang: language }).catch(() => {}); }, [language]);
  useEffect(() => {
    let un: (() => void) | undefined;
    let disposed = false;
    listen<string>('hosting-open-view', e => { if (e.payload === 'hosting') setCurrentView('hosting'); })
      .then(fn => { if (disposed) fn(); else un = fn; }).catch(() => {});
    return () => { disposed = true; un?.(); };
  }, []);

  const handleStopFromGlobal = async () => {
    try {
      await invoke('stop_training');
      // Sofortiges UI-Feedback — nicht auf das (optionale) Stop-Event warten
      updateJobStatus('stopped');
    } catch { /* ignore */ }
  };

  const handleNavigateToAnalysis = (versionId: string) => {
    setInitialAnalysisVersionId(versionId);
    setCurrentView('analysis');
    setShowDashboard(false);
    setIsDashMinimized(false);
    setCurrentJob(null);
    setCompletedVersionId(null);
    clearTraining();
  };

  // Synapse und Applications nutzen die ganze Flaeche (eigene Raender)
  const fullBleed = currentView === 'synapse' || currentView === 'applications';

  return (
    // Fensterwand (getoent mit dem Akzent), darauf Glas-Seitenleiste und eine
    // deckende Arbeitsflaeche. Ziehbarer Fensterrand: main.tsx.
    <div
      className={`ft-shell flex h-screen gap-2 p-2 ${currentView === 'synapse' ? 'ft-scope ft-synapse' : ''}`}
      style={{ background: 'var(--ft-wall)' }}
    >
      <Sidebar 
        // Das Studio ist eine Unterseite der Datensaetze — in der Seitenleiste
        // bleibt deshalb "Datensaetze" markiert statt gar nichts.
        currentView={currentView === 'studio' ? 'dataset' : currentView} 
        onViewChange={setCurrentView}
        userEmail={userData.email}
        memberName={userData.memberName}
        team={userData.team}
        freeUntil={userData.freeUntil}
        onSubscribe={onSubscribe}
        onLogout={onLogout}
      />
      
      <main className={`ft-sheet relative flex-1 min-w-0 rounded-[12px] ${fullBleed ? `overflow-hidden flex flex-col ${IS_MAC && currentView === 'synapse' ? 'pt-5' : ''}` : 'overflow-auto'}`}>
        <div className={fullBleed ? 'flex-none' : 'max-w-7xl mx-auto px-8 [&>*]:mt-5'}>
          <SetupIncompleteBar onFinish={onFinishSetup} />
        </div>
        <div className={fullBleed ? 'flex-1 min-h-0' : 'max-w-7xl mx-auto px-8 pt-7 pb-28'}>
          {renderView()}
        </div>
      </main>

      {/* App-weites Rechtsklick-Menü (nativ in Eingabefeldern, custom sonst) */}
      <AppContextMenu hasTeam={!!userData.team} />
      <AppWatcher />

      {/* Floating AI Coach */}
      <FloatingAICoach userId={userData.userId} />

      {/* Globales Mini-Training-Widget — sichtbar auf JEDER Seite solange minimiert */}
      {trainingState.isDashMinimized && (
        <GlobalTrainingProgress
          onNavigateToTraining={() => {
            setShowDashboard(true);
            setIsDashMinimized(false);
          }}
        />
      )}

      {/* Globales TrainingDashboard — overlay über dem aktuellen Inhalt, egal auf welcher Seite */}
      {trainingState.showDashboard && !trainingState.isDashMinimized && (
        <TrainingDashboard
          isOpen={true}
          isMinimized={false}
          onMinimize={() => {
            setIsDashMinimized(true);
          }}
          onMaximize={() => {
            setIsDashMinimized(false);
          }}
          onClose={() => {
            setShowDashboard(false);
            setIsDashMinimized(false);
            setCurrentJob(null);
            setCompletedVersionId(null);
            clearTraining();
          }}
          mode={trainingState.mode}
          modelName={trainingState.modelName}
          datasetName={trainingState.datasetName}
          config={trainingState.config as any}
          job={trainingState.currentJob}
          lossPoints={trainingState.lossPoints}
          statusMessage={trainingState.statusMessage}
          sessionId={trainingState.sessionId}
          startedAt={trainingState.dashStartedAt}
          onStop={handleStopFromGlobal}
          completedVersionId={trainingState.completedVersionId}
          startedBy={trainingState.startedBy}
          onNavigateToAnalysis={handleNavigateToAnalysis}
        />
      )}
    </div>
  );
}
