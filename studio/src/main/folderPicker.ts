export interface FolderDialogOptions {
  title: string;
  buttonLabel: string;
  properties: "openDirectory"[];
}

export type ShowFolderDialog = (options: FolderDialogOptions) => Promise<{ canceled: boolean; filePaths: string[] }>;

/** The folder the user chose, or null when they cancelled. Only its path is returned; nothing is read. */
export async function pickFolder(show: ShowFolderDialog): Promise<string | null> {
  const { canceled, filePaths } = await show({
    title: "Choose a sample folder",
    buttonLabel: "Add folder",
    properties: ["openDirectory"],
  });
  return canceled ? null : (filePaths[0] ?? null);
}
