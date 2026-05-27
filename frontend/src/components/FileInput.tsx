import { useRef } from "react";

interface Props {
  file: File | null;
  onChange: (f: File | null) => void;
  accept: string;
  hint: string;
  disabled?: boolean;
}

export function FileInput({ file, onChange, accept, hint, disabled }: Props) {
  const ref = useRef<HTMLInputElement>(null);
  return (
    <label
      className="file-input"
      onClick={(e) => { if (disabled) e.preventDefault(); }}
    >
      <input
        ref={ref}
        type="file"
        accept={accept}
        onChange={(e) => onChange(e.target.files?.[0] ?? null)}
        disabled={disabled}
      />
      {file ? (
        <>
          <div className="filename">{file.name}</div>
          <small>{(file.size / 1024).toFixed(1)} KB — click to change</small>
        </>
      ) : (
        <>
          <div>Drop or click to upload</div>
          <small>{hint}</small>
        </>
      )}
    </label>
  );
}
